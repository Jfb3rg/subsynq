from pathlib import Path
import tempfile
import unittest

import language_unit_cache as cache


class Remote(unittest.TestCase):
    def test_p23_revision_and_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            args = dict(directory=directory, audio='1'*64, device='cloud-vast', track='0:1',
                        runtime='a'*64, revision='b'*40)
            item = dict(context_start=1.,context_end=2.)
            def partition(**changes):
                return cache.remote_labels(**{**args, **changes})
            def hit(**changes):
                return partition(**changes).get(item,'whisper', source_sha256='c'*64)
            answer = dict(language='de',probability=.9,source_sha256='c'*64,
                          validation=dict(schema='model-response-v1',status='valid',reasons=[],
                                          model='large-v3',role='language-label',device='cuda'))
            self.assertIsNone(hit())
            first = partition()
            first.put(item,'whisper',answer)
            first.save()
            self.assertEqual(hit(), answer)
            for change in (dict(revision='c'*40), dict(revision=None), dict(runtime='e'*64),
                           dict(track='0:2'), dict(audio='d'*64),dict(device='cloud-other')):
                self.assertIsNone(hit(**change))
            self.assertIsNone(partition().get(item,'whisper',source_sha256='d'*64))
            item.update(context_end=2.1)
            bad = partition()
            bad.put(item,'whisper',dict(answer,error='lost'))
            bad.save()
            self.assertIsNone(hit())
            self.assertNotIn('https:',next(Path(directory).glob('*.json')).read_text())

    def test_p23_whole_route_releases_on_full_hit_and_cold_miss(self):
        import test_582_dialogue_gaps
        from unittest.mock import Mock
        harness = test_582_dialogue_gaps.DialogueGaps()
        self.addCleanup(harness.doCleanups)
        with tempfile.TemporaryDirectory() as directory:
            pinned = ('e'*40, 'b'*64)
            for identity, cold in [(pinned, True), (pinned, False), (None, True),
                                   (('f'*40, 'b'*64), True), (pinned, False)]:
                with self.subTest(identity=identity):
                    observe = Mock()
                    state = harness.recover('cloud-vast', cache_dir=directory, identity=identity, observe=observe)
                    worker = observe.call_args.args[0]
                    self.assertTrue(worker.qwen_language_batch.called)
                    self.assertEqual(worker.whisper_language_batch.called, cold)
                    self.assertGreaterEqual(worker.release_cloud_gpu_memory.call_count, 3)
                    self.assertEqual(state['status'], 'complete')
