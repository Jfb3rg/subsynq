import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import source_audit_report as audit
import worker
from test_572_source import sample, replies, apply


class AuditIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        db = self.root / 'db'
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute('CREATE TABLE metadata(key,value)')
            conn.execute("INSERT INTO metadata VALUES('instance_id','isolate')")
        self.local = SimpleNamespace(device='cpu', attempt=1)
        self.enterContext(patch.multiple(worker, CONFIG=self.root, DATABASE=db,
                                         MODEL_JOB=self.local, STANDARD_PIPELINE=True))
        self.job = dict(id=14, media_path='/private/test.mkv', audio_stream=0)
        self.rows = [sample('我们一起出发', key=0)]
        self.enterContext(patch.object(audit, 'enabled', return_value=True))

    def test_partial_and_every_final_outcome_uses_a_separate_run(self):
        for sequence, (error, outcome) in enumerate(((worker.JobCancelled, 'cancelled'),
                (RuntimeError, 'failed'), (worker.SourceQualityError, 'quality_failed'), (None, 'passed')), 1):
            def decide(job, rows, *args, **kwargs):
                r = replies(rows[0], 'cpu')
                job['reread_rows'] = [r]
                apply(rows[0], r)
                worker.audit_checkpoint(job, rows, 'initial')
                report = audit.load(self.root, job, 'isolate')
                self.assertFalse(report['complete'])
                self.assertEqual(report['counts']['read_again'], 1)
                if error:
                    raise error('SECRET')
                return []
            with patch.object(worker, 'assess_source_with_reread', side_effect=decide):
                if error:
                    with self.assertRaisesRegex(error,'SECRET'):
                        worker.audited_source(self.job,self.rows)
                else:
                    self.assertEqual(worker.audited_source(self.job,self.rows), [])
            report = audit.load(self.root, self.job, 'isolate')
            self.assertTrue(report['complete'])
            self.assertEqual((report['sequence'],report['outcome'],report['track']), (sequence,outcome,0))
            self.assertNotIn('SECRET', str(report))
            self.assertNotIn('/private/', str(report))
        self.local.attempt = 2
        with patch.object(worker, 'assess_source_with_reread', return_value=[]):
            worker.audited_source(self.job,self.rows)
        self.assertEqual(audit.load(self.root,self.job,'isolate')['attempt'], 2)
        self.assertEqual(len(list((self.root / audit.FOLDER).glob('*.json'))),5)

    def test_failure_writing_does_not_change_success_stops_or_cancellation(self):
        for stage in ('begin','checkpoint'):
            log = io.StringIO()
            with patch.object(audit,stage,side_effect=OSError('secret path')), redirect_stdout(log):
                with patch.object(worker,'assess_source_with_reread',return_value=[0]):
                    self.assertEqual(worker.audited_source(self.job,self.rows), [0])
                for error in (worker.JobCancelled, worker.SourceQualityError, RuntimeError):
                    with patch.object(worker,'assess_source_with_reread',side_effect=error('original')):
                        with self.assertRaisesRegex(error,'original'):
                            worker.audited_source(self.job,self.rows)
            self.assertIn('OSError', log.getvalue())
            self.assertNotIn('secret', log.getvalue())

    def test_real_gate_appears_in_queue_without_quoting_the_source(self):
        import server
        job = dict(self.job, _audit_instance='isolate', status='quality_failed', message='stopp', progress=0)
        def flag(rows, *args, broken, findings, **opts):
            broken.append(0)
            findings.append(dict(id=0, kind='text', stage='source_audit', status='open'))
            return [0]
        with patch.object(server, 'CONFIG', self.root), patch('cue_tails.verify',return_value=[]), \
                patch.multiple(worker, review_paused=lambda: False, update_job=lambda *a,**k:None,
                               assess_source_quality=flag, reread_flagged_rows=lambda *a:[]):
            with self.assertRaises(worker.BrokenSourceRows):
                worker.audited_source(job, self.rows)
            for lang, excerpt in [('sv','1 av 1'), ('en','1 of 1')]:
                html = server.render_queue_job_row(job, {}, 'token', cancellable=False, lang=lang)
                self.assertIn(excerpt, html)
                self.assertNotIn(self.rows[0]['source'], html)
                self.assertNotIn('tidigare körning', html)

    def test_preflight_failure_and_device_change_never_reuse_the_old_outcome(self):
        import source_audit_view
        self.local.attempt = 2
        with patch.object(worker,'assess_source_with_reread',return_value=[]):
            worker.audited_source(self.job,self.rows)
        worker.mark_source_retry(self.job)
        self.job['status'] = 'failed'
        self.assertEqual(source_audit_view.queue_summary(self.root,self.job,'isolate'), '')
        self.local.attempt = 1
        self.local.device = 'cloud-vast'
        with patch.object(worker,'assess_source_with_reread',side_effect=worker.JobCancelled):
            with self.assertRaises(worker.JobCancelled):
                worker.audited_source(self.job,self.rows)
        report = audit.load(self.root,self.job,'isolate')
        self.assertEqual((report['sequence'],report['attempt'],report['outcome']), (3,1,'cancelled'))
        self.assertEqual(audit.load(self.root,self.job,'isolate',attempt=2)['outcome'],'passed')
