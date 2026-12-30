import copy
import hashlib
import tempfile
import unittest
from unittest.mock import Mock, patch

import residual_speech as recovery
from speech_risks import residuals, RATE
from source_judge import fragment_comparison

G = 1024**3


def word(text, a, b):
    return dict(text=text, start=a, end=b)


def fixture(width=2, support=0.45, language='en'):
    u = dict(start=1.0, end=7.0, language=language, status='candidate')
    offset = 1.0 + width + 0.15
    r = dict(
        id=19,
        start=offset,
        end=6.9,
        source='Later.',
        source_language=language,
        asr_words=[word('Later.', offset, 6.9)],
    )
    signal = dict(start=1.0, end=1.0 + support)
    return dict(units=[u], strict_speech=[signal, dict(signal)]), [r]


class Gaps(unittest.TestCase):
    def test_strict_union_and_exact_samples(self):
        for width in (0.399, 0.4 - 1 / RATE, 0.4, 0.401):
            for signal in (0.249, 0.25 - 1 / RATE, 0.25, 0.251):
                routing, rows = fixture(width, signal)
                found = residuals(routing, rows, [], 120)
                self.assertEqual(len(found), int(width >= 0.4 and signal >= 0.25))
                if found:
                    self.assertEqual(found[0]['strict_ms'], round(signal * 1000))
                    self.assertAlmostEqual(found[0]['end'], 1.0 + width)

    def test_shared_threshold_and_unknown_speech(self):
        for delta in (-1 / RATE, 0, 1 / RATE):
            routing, rows = fixture(4.5 + delta)
            self.assertEqual(len(residuals(routing, rows, [], 120)), int(delta <= 0))
        routing, rows = fixture()
        routing['strict_speech'] = [dict(start=0.68, end=1.1)]
        (hit,) = residuals(routing, rows, [], 120)
        self.assertEqual((hit['language'], hit['status'], hit['strict_ms']), (None, 'unknown_language', 320))

    def test_late_and_interior_and_no_strict(self):
        routing, rows = fixture()
        routing['strict_speech'] = []
        self.assertFalse(residuals(routing, rows, [], 120))
        routing['strict_speech'] = [dict(start=6.2, end=6.8)]
        r = rows[0]
        r['asr_words'][0]['end'] = r['end'] = 6
        self.assertEqual(residuals(routing, rows, [], 120)[0]['start'], 6.15)
        r['end'] = 7
        r['asr_words'].append(word('Now.', 6.95, 7))
        self.assertEqual(residuals(routing, rows, [], 120)[0]['status'], 'occupied')
        r['asr_words'][1]['start'] = 5
        self.assertEqual(residuals(routing, rows, [], 120)[0]['status'], 'invalid_timing')
        r.pop('asr_words')
        self.assertEqual(residuals(routing, rows, [], 120)[0]['status'], 'invalid_timing')

    def test_context_is_only_a_hint(self):
        routing, rows = fixture()
        reading = dict(
            start=0.0,
            end=5.0,
            owner_start=3.0,
            owner_end=4.0,
            status='timed',
            language='en',
            reading=dict(items=[word('Maybe', 1.25, 1.8)]),
        )
        original = copy.deepcopy(reading)
        self.assertTrue(residuals(routing, rows, [reading], 120)[0]['hint'])
        self.assertEqual(original, reading)
        reading['reading']['time_unit'] = 'ms'
        self.assertFalse(residuals(routing, rows, [reading], 120)[0]['hint'])
        routing['units'].append(dict(routing['units'][0], language='fr'))
        self.assertEqual(residuals(routing, rows, [reading], 120)[0]['status'], 'protected_boundary')

    def test_conflict_requires_same_interval(self):
        old = dict(source='Why', start=1, end=2)
        for text, reason in [
            ('Why', 'same_family_context_agreement'),
            ('Why now?', 'possible_completion'),
            ('Who is it?', 'conflict'),
        ]:
            self.assertEqual(fragment_comparison(old, [dict(old, source=text)]), reason)
        self.assertEqual(fragment_comparison(old, [dict(old, start=2, end=4)]), 'unverified')

    def test_shared_ceiling(self):
        for t, expected in [(15, 1), (60, 1), (61, 2), (139.598, 3), (7200, 6)]:
            self.assertEqual(recovery.capacity({}, {}, t), expected)
        self.assertEqual(recovery.capacity({'_edge_windows_used': 5}, {}, 139), 1)
        self.assertEqual(recovery.capacity({}, dict(budgets={'unread': {'selected': 150}}), 139), 0)
        self.assertEqual(recovery.capacity({}, dict(boundary_findings=[dict(status='unresolved')] * 3), 139), 0)


class Reads(unittest.TestCase):
    def setUp(self):
        self.routing, self.rows = fixture()
        self.plan = {}
        self.job = dict(id=7, language_reader_plan=self.plan)
        self.worker = Mock(
            SourceQualityError=RuntimeError, QWEN_TO_WHISPER={'English': 'en'}, QWEN_ASR_ENABLED=False
        )
        self.worker.review_paused.return_value = False
        self.worker.is_cloud_cpu.return_value = False
        self.worker.cloud_base_url.return_value = None
        self.models = Mock()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        self.raw = dict(text='Open it.', items=[word('Open', 0.55, 0.8), word('it.', 0.81, 1.1)])
        digest = hashlib.sha256(b'clip').hexdigest()
        self.proof = dict(
            copy.deepcopy(self.raw),
            language='en',
            name='whisper-large-v2',
            validation=dict(status='valid', audio_sha256=digest),
            clip_sha256=digest,
        )

        def decode(job, media, models, device, region, clip, **kw):
            clip.write_bytes(b'clip')

            earlier = origin.setdefault('start', region['start']) - region['start']
            if not earlier:
                return self.raw
            return dict(self.raw, items=[dict(i, start=i['start'] + earlier, end=i['end'] + earlier) for i in self.raw['items']])

        origin = {}
        self.worker.read_language_region.side_effect = decode

        def mock(module, name, value):
            p = patch.object(module, name, return_value=value)
            self.addCleanup(p.stop)
            return p.start()

        self.available = mock(recovery.reread, '_blocked', None)
        self.second = mock(recovery.reread, 'second_reading', self.proof)
        self.qwen = mock(recovery.reread, 'qwen_reading', None)
        self.memory = mock(recovery.performance, 'memory', dict(limit=8 * G, current=G, available=4 * G, anon=G, file=0, inactive_file=0))

    def check(self, device='cpu'):
        return recovery.recover(
            self.worker,
            self.job,
            {},
            self.models,
            device,
            None,
            self.routing,
            self.rows,
            self.plan,
            self.folder,
            120,
        )['statuses']

    def test_two_families_once_and_unchanged_neighbour(self):
        original = self.rows[0]
        self.assertEqual(self.check(), {'inserted': 1})
        self.assertIs(self.rows[1], original)
        self.assertEqual(self.rows[0]['source'], 'Open it.')
        self.assertNotIn('inserted', self.check())
        self.worker.read_language_region.assert_called_once()
        self.qwen.assert_not_called()

    def test_mismatch_and_unavailable_never_insert(self):
        for changes in (
            dict(language='de'),
            dict(name='parakeet-en-v2'),
            dict(clip_sha256='0' * 64),
            dict(text='Open it. Open it.'),
            dict(text='Close it.'),
            dict(language=None),
            dict(items=[word('Open', 0.3 - 1 / RATE, 0.8), word('it.', 0.81, 1.1)]),
            dict(items=[word('Open', 1.4, 1.5), word('it.', 1.6, 1.7)]),
        ):
            self.job['_edge_windows_used'] = 0
            self.second.return_value = dict(self.proof, **changes)
            self.assertNotIn('inserted', self.check())
            self.second.assert_called()
            self.assertEqual(len(self.rows), 1)
        self.second.return_value = None
        self.job['_edge_windows_used'] = 0
        self.assertNotIn('inserted', self.check())

    def test_no_load_when_blocked(self):
        self.assertEqual(self.check('cloud-cuda'), {'wrong_executor': 1})
        self.plan.update(execution_device='cloud-cuda')
        self.assertEqual(self.check(), {'wrong_source': 1})
        self.plan.clear()
        self.worker.review_paused.return_value = True
        self.assertEqual(self.check(), {'paused': 1})
        self.worker.review_paused.return_value = False
        self.memory.return_value = {}
        self.assertEqual(self.check(), {'memory_margin': 1})
        self.routing, self.rows = fixture(language='de')
        self.assertEqual(self.check(), {'no_independent_witness': 1})
        self.plan.update(boundary_forbidden=[(1.9, 2.0)])
        self.assertEqual(self.check(), {'protected_boundary': 1})
        self.worker.read_language_region.assert_not_called()

    def test_same_proof_simulated_devices(self):
        for device in ('nvidia-cuda', 'cloud-cuda'):
            self.routing, self.rows = fixture()
            self.worker.cloud_base_url.return_value = 'remote' if device.startswith('cloud') else None
            import time
            gpu = dict(device_free_bytes=2*G, device_total_bytes=8*G)
            group = dict(current_bytes=G, limit_bytes=8*G, available_bytes=4*G,
                         anon_bytes=G, file_bytes=0, inactive_file_bytes=0, oom=0, oom_kill=0)
            self.models.remote.runtime_state = dict(last_clip=dict(measured=time.monotonic(),
                memory=dict(cuda=gpu, cgroup_after=group)))
            with patch('parakeet_process.whisper_cuda_memory', return_value=gpu), patch('word_check.local_gpu_block', return_value=None):
                self.assertEqual(self.check(device), {'inserted': 1})
            self.assertEqual(self.worker.read_language_region.call_args.args[3], device)

    def test_release_on_failure(self):
        self.worker.read_language_region.side_effect = ValueError()
        self.assertEqual(self.check(), {'invalid_reading': 1})
        self.assertEqual(self.job['_edge_windows_used'], 1)
        self.assertEqual(self.job['_edge_window_misses'], 1)
        self.models.release_whisper.assert_called_once()
        self.models.release_qwen.assert_called_once()
        self.worker.release_cloud_gpu_memory.assert_called_once()

    def test_missing_clip_does_not_replace_a_neighbour(self):
        old = copy.deepcopy(self.rows)
        self.worker.read_language_region.side_effect = FileNotFoundError()
        self.assertEqual(self.check(), {'missing_clip': 1})
        self.assertEqual(old, self.rows)
        self.models.release_whisper.assert_called_once()

    def test_stale_neighbour_after_confirmation(self):
        def changed(*args):
            self.rows[0]['start'] = 1.7
            return self.proof

        self.second.side_effect = changed
        self.assertEqual(self.check(), {'occupied': 1})
        self.assertEqual(len(self.rows), 1)

    def test_unmapped_signal_through_an_existing_row_stays_open(self):
        self.routing.update(units=[], strict_speech=[dict(start=3.5, end=6.5)])
        self.rows[0]['asr_words'] = [word('Start', 3.15, 3.8), word('End', 6.2, 6.9)]
        self.assertEqual(self.check(), {'occupied': 1})
        self.worker.read_language_region.assert_not_called()

    def test_fragment_repetition_at_another_time_is_not_a_completion(self):
        old = dict(start=1, end=2, source='Look', asr_words=[word('Look', 1, 2)])
        later = dict(start=1, end=4, source='Now look', asr_words=[word('Now', 1, 2), word('look', 2, 4)])
        self.assertEqual(fragment_comparison(old, [later]), 'conflict')

    def test_strict_signal_elsewhere_in_the_same_gap_is_not_support(self):
        self.routing['strict_speech'] = [dict(start=2.0, end=2.5)]
        self.assertEqual(self.check(), {'insufficient_speech': 1})
        self.second.assert_not_called()

    def test_failed_primary_receipt_does_not_get_a_vote(self):
        self.raw['validation'] = dict(status='invalid')
        self.assertEqual(self.check(), {'unverified_reader': 1})
        self.second.assert_not_called()
