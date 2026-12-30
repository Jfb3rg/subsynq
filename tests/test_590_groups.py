from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace
import os
import unittest

import reader_groups
import worker


class Groups(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SUBSYNQ_READER_GROUPS='1', SUBSYNQ_LABEL_GROUPS='1'))
        self.enterContext(patch('residual_speech.memory_ready', return_value=True))
        self.job = {'id':9,'_owner':'test'}
        self.f = SimpleNamespace(MODEL_JOB=SimpleNamespace(job_id=9,attempt=1,device='cpu'))
        self.region = dict(reader=dict(id='general',name='large-v3',kind='generalist'),start=1.,end=3.)

    def test_p09_bounded_owner_and_pressure(self):
        m = SimpleNamespace(active=object(), attempt=1, remote=None)
        def reuse():
            return reader_groups.reuse(self.f,self.job,m,'cpu',self.region)
        self.assertFalse(reuse())
        self.assertTrue(all(reuse() for i in range(3)))
        self.assertFalse(reuse())
        self.assertTrue(reuse())
        self.job['_owner']='other'
        self.assertFalse(reuse())
        with patch('residual_speech.memory_ready',return_value=False):
            self.assertFalse(reuse())
        m.active=object()
        self.assertFalse(reuse())

    def test_p09_real_session_identity_and_release(self):
        models=worker.SequentialASRModels(None)
        models.attempt=1
        calls=[]
        def create(*a, **k):
            model=Mock()
            calls.append(model)
            return model
        with patch.object(worker,'WhisperModel',side_effect=create), patch.object(worker,'trim_cpu_allocator'):
            try:
                for i in range(13):
                    flag = reader_groups.reuse(self.f,self.job,models,'cpu',self.region)
                    models.create_whisper('large-v3',device='cpu',reuse=flag)
                    reader_groups.loaded(models)
            finally:
                models.close()
        self.assertEqual(len(calls),4)
        for instance in calls:
            instance.model.unload_model.assert_called_once()

    def test_p10_largest_first_and_restore_by_index(self):
        lengths=list(range(1,18))
        items = [dict(context_start=3., context_end=3.+t/10) for t in lengths]
        for device in ('cpu','nvidia-cuda','cloud-vast'):
            groups=list(reader_groups.labels(list(range(17)), items, device, Mock()))
            self.assertEqual([len(g) for g in groups],[8,8,1])
            self.assertGreaterEqual(max(groups[0]),max(groups[1]))
            observed=[None]*len(items)
            for group in groups:
                for i,answer in zip(group,[lengths[j] for j in group]):
                    observed[i]=answer
            self.assertEqual(observed,lengths)
        with patch('residual_speech.memory_ready',return_value=False):
            self.assertEqual(list(reader_groups.labels([0,2,4],items,'cpu',Mock())),[[0,2,4]])

    def test_trial_display_counts_activity_and_ignores_legacy_absence(self):
        import cpu_performance
        import job_performance
        metrics = cpu_performance.trial_settings(dict(os.environ, SUBSYNQ_REPAIR_BATCH='1'))
        metrics.update(trial_reader_hits=9, trial_labels_reordered=25, trial_batch_attempts=3)
        html = job_performance._trial_attempt(dict(number=1, metrics=metrics, outcome='completed'), 'sv')
        for label in ('9 gånger', '25 omordnade klipp', '3 anropsförsök'):
            self.assertIn(label, html)


def comparison(lengths, regions):
    from hashlib import sha256
    import compare_repair_batch as repairs
    from test_583_series import Series, Child, group, wav
    items = [dict(context_start=0., context_end=s) for s in lengths]
    clips = [wav(round(seconds*16000), n % 250) for n, seconds in enumerate(lengths)]
    job = dict(id=7, _owner='synthetic')
    results = {}
    for trial in ('off', 'readers', 'labels', 'repair', 'all'):
        flags = dict(SUBSYNQ_READER_GROUPS=str(int(trial in ('readers', 'all'))),
                     SUBSYNQ_LABEL_GROUPS=str(int(trial in ('labels', 'all'))),
                     SUBSYNQ_REPAIR_BATCH=str(int(trial in ('repair', 'all'))))
        server = Series()
        server.setUp()
        try:
            with patch.dict(os.environ, flags), patch('residual_speech.memory_ready', return_value=True), \
                    patch.object(worker, 'WhisperModel', side_effect=lambda *a, **k: Mock()) as create, \
                    patch.object(worker, 'trim_cpu_allocator'), patch.object(worker.gc, 'collect'):
                models = worker.SequentialASRModels(None)
                try:
                    for region in regions:
                        reuse = reader_groups.reuse(server.w, job, models, 'cpu', region)
                        models.create_whisper(region['reader']['name'], device='cpu', reuse=reuse)
                        reader_groups.loaded(models)
                finally:
                    models.close()
                replies = [None] * len(items)
                with server.series('languages'):
                    for indexes in reader_groups.labels(list(range(len(items))), items, 'cpu', models):
                        reply = server.send(group(*(clips[i] for i in indexes)), op='languages')
                        for i, value in zip(indexes, reply['languages'], strict=True):
                            replies[i] = value['source_sha256']
                server.assertEqual(Child.starts, Child.closed)
                server.assertEqual(replies, [sha256(clip).hexdigest() for clip in clips])
                rows, findings = repairs.material(repairs.CASES * 2)
                review = repairs.run(rows, findings, batch=flags['SUBSYNQ_REPAIR_BATCH'] == '1')
                counts = review['summary']
                server.assertEqual(counts['other_rows_changed'], 0)
                server.assertEqual(counts['corrected'], counts['flagged'])
                server.assertEqual(counts['left_reserved'], 0)
                results[trial] = (create.call_count, Child.starts, counts['repair_requests'])
        finally:
            server.doCleanups()
    return results


class Combined(unittest.TestCase):
    def test_isolated_and_combined_cold_starts_and_warm_handoffs(self):
        lengths = [1., 1.5, 2., 2., 3., 1., .4, 1.2, 2., .7, 1., 1., .4, 1.5, 2., 3.2]
        regions = [dict(reader=dict(name='large-v3', id='general'))] * len(lengths)
        self.assertEqual(comparison(lengths, regions), {
            'off': (16, 2, 6), 'readers': (4, 2, 6), 'labels': (16, 1, 6), 'repair': (16, 2, 3),
            'all': (4, 1, 3)})
