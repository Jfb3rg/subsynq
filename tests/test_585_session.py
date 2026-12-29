"""Only synthetic cues and a disposable queue. No models or service endpoints."""
import contextlib
import io
import json
import sqlite3
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import worker as w
import job_attempts
import local_engine_guard as guard
import specialist_translation as st
import translation_identity
import translation_session as session
import translation_settings as settings
import translation_recovery as tr
import translation_retry_evidence as evidence
import job_performance


def rows(n=3):
    return [dict(id=i, start=2.*i, end=2.*i+1, source='Look at the sky.',
                 source_language='en', speaker=0, reading_parents=['old']) for i in range(n)]


class DraftTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.path = self.root/'queue.db'
        self.db = stack.enter_context(contextlib.closing(sqlite3.connect(self.path)))
        self.db.executescript("""
        CREATE TABLE metadata(key primary key,value);
        INSERT INTO metadata VALUES('instance_id','local'),('translation_resume','1'),('translation_recovery','1');
        CREATE TABLE subtitle_jobs(id integer primary key, status, updated_at, media_path);
        """)
        (self.root/'sample').write_bytes(b'fake content')
        self.job = {'media_path':str(self.root/'sample'),'audio_stream':0,
                    'language_reader_plan':{'audio_sha256':'5'*64}}
        self.model = 'gemma4:12b'
        self.engine = dict(digest='b'*64,model=self.model,engine_version='1')
        self.url = 'http://example.invalid/api/generate'
        self.local = SimpleNamespace(used=False,device='cpu',phase='translation',attempt=1,active_model=None,
                                     cloud_models=None,cloud_loaded=None)
        for name,value in dict(DATABASE=self.path,CONFIG=self.root,MODEL_JOB=self.local,STANDARD_PIPELINE=True,
                               TRANSLATE_URL=self.url,_CONTROL=None,require_text_model=Mock(),update_job=Mock(),
                               log_model_timing=Mock(),shown_model_name=lambda x:x).items():
            stack.enter_context(patch.object(w,name,value))
        self.probe = stack.enter_context(patch.object(translation_identity,'profile',return_value=self.engine))
        self.sender = stack.enter_context(patch.object(tr,'open_request',side_effect=self.answer))
        self.ready = stack.enter_context(patch.object(tr,'wait_ready',return_value=True))
        self.metrics = {}
        def add(key,value=1):
            self.metrics[key] = self.metrics.get(key,0)+value
        stack.enter_context(patch.object(w.performance,'add',side_effect=add))
        stack.enter_context(patch.object(w.performance,'draft_value',side_effect=self.metrics.__setitem__))
        self.fail_at = None
        self.claim(1)

    def claim(self, number):
        with self.db as db:
            db.execute("UPDATE subtitle_jobs SET status='failed', updated_at=datetime('now')")
            db.execute("INSERT OR REPLACE INTO subtitle_jobs VALUES(?,'translating',datetime('now'),?)",
                       (number,self.job['media_path']))
            self.job.update(id=number,_owner=job_attempts.claim(db,number))
            self.local.job_id=number
        self.sender.reset_mock()

    def answer(self, request, **kwargs):
        if self.fail_at == self.sender.call_count:
            raise ConnectionResetError('private detail')
        return io.BytesIO(json.dumps(dict(model=self.model,done=True,done_reason='stop',
                                          response='Se på himlen.')).encode())

    def translate(self, items, *, fixed=False):
        with session.base(w,self.job,'sv'):
            return st.translate_rows(items,model=self.model,target_key='sv',target_language='Swedish',
                                     identify_language=lambda r:'en',call=w.call_ollama,cancelled=lambda:None,
                                     language_basis={r['id']:'specialist' for r in items},fixed=fixed,
                                     context_rows=items)

    def test_long_restart_229_of_630(self):
        sample = rows(630)
        self.fail_at=230
        with self.assertRaisesRegex(RuntimeError,'Okänt sändningsläge'):
            self.translate(sample)
        self.assertEqual(self.metrics['draft_sv_stored'],229)
        self.assertIsNone(st._draft.get())
        self.fail_at=None
        self.claim(2)
        for r in sample:
            r['reading_parents']=['new']
        result=self.translate(sample)
        self.assertEqual(len(result),630)
        self.assertEqual(self.sender.call_count,401)
        self.assertEqual(self.metrics['draft_sv_hits'],229)
        self.assertEqual(result[0]['reading_parents'],['new'])
        self.assertTrue(all(r['sv']=='Se på himlen.' for r in result))

    def test_stable_references_keep_owner_checks(self):
        a,b = rows(),rows()
        b[0]['reading_parents']=['changed']
        self.assertNotEqual(evidence.identity(a[0]),evidence.identity(b[0]))
        self.assertNotEqual(st.occurrence(a,0,0,2),st.occurrence(b,0,0,2))
        self.assertEqual(st.stable_reference(a[0]),st.stable_reference(b[0]))
        self.assertNotEqual(st.stable_reference(a[0]),st.stable_reference(dict(a[0],speaker=None)))
        self.assertNotEqual(st.stable_reference(a[0]),st.stable_reference(dict(a[0],source_unclear=True)))
        self.translate(a,fixed=True)
        self.claim(2)
        self.translate(b,fixed=True)
        self.assertEqual(self.sender.call_count,0)

    def test_context_and_model_change(self):
        sample=rows()
        self.translate(sample)
        self.claim(2)
        sample[1]['source']='Stop at the light.'
        self.translate(sample)
        self.assertEqual(self.sender.call_count,3)
        self.claim(3)
        self.probe.return_value=dict(self.engine,digest='c'*64)
        self.translate(sample)
        self.assertEqual(self.sender.call_count,3)
        self.claim(4)
        self.job['audio_stream']=2
        self.translate(sample)
        self.assertEqual(self.sender.call_count,3)

    def test_cloud_reuses_only_verified_answers(self):
        w.TRANSLATE_URL='https://invalid/lease/ollama/api/generate'
        self.local.device='cloud-vast'
        with patch('gpu_policy.require_cloud_gpu',side_effect=lambda u,r,*a,**kw:r) as gate:
            self.translate(rows())
            self.assertEqual(gate.call_count,3)
            self.claim(2)
            self.local.device='cloud-runpod'
            self.translate(rows())
            self.assertEqual(self.sender.call_count,0)
            self.assertEqual(gate.call_count,3)
            self.claim(3)
            self.probe.return_value=None
            self.translate(rows())
            self.assertEqual(gate.call_count,6)

    def test_recovery_bound_and_unknown_delivery(self):
        self.sender.side_effect=[ConnectionRefusedError(),self.answer(None)]
        self.translate(rows(1))
        self.assertEqual((self.sender.call_count,self.ready.call_count),(2,1))
        self.assertEqual(self.metrics['draft_sv_recovered'],1)
        self.assertLessEqual(self.sender.call_args.kwargs['deadline']-time.monotonic(),90)
        self.assertEqual(self.sender.call_args_list[0].args[0].data,self.sender.call_args.args[0].data)
        for code in (502,500):
            self.claim(code)
            self.job['audio_stream']=code
            self.sender.side_effect=urllib.error.HTTPError(self.url,code,'private',{},io.BytesIO(b'{"error":"unexpected EOF"}'))
            with self.assertRaisesRegex(RuntimeError,'Tjänstefel'):
                self.translate(rows(1))
            self.assertEqual(self.sender.call_count,1)

    def test_no_retry_after_timeout_or_disconnect(self):
        for bad in (TimeoutError(),ConnectionResetError()):
            self.sender.reset_mock()
            self.sender.side_effect=bad
            with self.assertRaises(RuntimeError):
                self.translate(rows(1))
            self.assertEqual(self.sender.call_count,1)
        self.assertFalse(self.ready.called)

    def test_block_identity_and_pause(self):
        self.translate(rows())
        self.claim(2)
        self.probe.side_effect=[self.engine,dict(self.engine,digest='f'*64)]
        with self.assertRaisesRegex(RuntimeError,'Modellidentiteten'):
            self.translate(rows())
        self.assertFalse(self.sender.called)
        self.probe.side_effect=None
        w.require_text_model.side_effect=RuntimeError('paused')
        with self.assertRaisesRegex(RuntimeError,'paused'):
            self.translate(rows())
        self.assertFalse(self.sender.called)

    def test_settings_discard_and_both_languages(self):
        self.translate(rows(1))
        self.assertEqual(settings.change(self.path,{'action':['discard']}),'busy')
        with self.db as db:
            db.execute("UPDATE subtitle_jobs SET status='failed'")
        self.assertEqual(settings.change(self.path,{'action':['discard']}),'discard')
        session.maintain(w)
        self.claim(2)
        self.translate(rows(1))
        self.assertEqual(self.sender.call_count,1)
        for lang in ('sv','en'):
            html=settings.render(self.path,'"<token>',lang)
            self.assertNotIn('<token>',html)
            self.assertIn('translation_resume',html)
            self.assertIn('Sparade svar 2' if lang=='sv' else 'Saved answers 2',job_performance._drafts(self.metrics,lang))

    def test_unknown_identity_no_replay_and_flag_off(self):
        self.probe.return_value=None
        self.translate(rows())
        self.assertEqual(self.metrics['draft_sv_identity'],3)
        self.claim(2)
        self.probe.reset_mock()
        with self.db as db:
            db.execute("UPDATE metadata SET value='0' WHERE key LIKE 'translation_%'")
        self.translate(rows())
        self.assertFalse(self.probe.called)
        self.assertEqual(self.sender.call_count,3)

    def test_waiting_cannot_clear_without_proof(self):
        guard.mark(self.path,self.url,self.model)
        with patch.object(guard,'resident',side_effect=[TimeoutError(),[{'model':'other'}],[]]):
            self.assertTrue(guard.waiting(self.path,self.url,self.local))
            self.assertTrue(guard.waiting(self.path,self.url,self.local))
            self.assertFalse(guard.waiting(self.path,self.url,self.local))


    def test_worker_rechecks_translation_and_separates_targets(self):
        sample = rows(2)
        languages = {'verified_local_languages': {'0': 'en', '1': 'en'}}
        with (patch.object(w, 'source_audit_language_context', return_value=languages),
              patch.object(w, 'alternative_translators', return_value=[]),
              patch.object(w, 'SPECIALIST_TRANSLATION_MODEL', self.model),
              patch.object(w, 'restore_source_punctuation'),
              patch.object(w, 'review_and_save_translation') as review):
            for job in (2,3):
                self.claim(job)
                w.translate_and_review(self.job, sample)
                self.assertEqual(self.sender.call_count, 2 if job==2 else 0)
                self.assertIsNone(st._draft.get())
            self.assertEqual(review.call_count, 2)
            languages['verified_local_languages'] = {'0': 'fr', '1': 'fr'}
            sample = [dict(r, source='Regarde le ciel.', source_language='fr') for r in sample]
            for job in (4,5):
                self.claim(job)
                with session.base(w,self.job,'en'):
                    result = w.translate(self.job, sample, target_key='en', target_language='English')
                self.assertTrue(all('en' in r for r in result))
                self.assertEqual(self.sender.call_count, 2 if job==4 else 0)
            self.assertEqual(self.metrics['draft_en_hits'], 2)

    def test_live_cloud_lease_bounds_replay_and_dispatch(self):
        import threading
        self.local.device = 'cloud-vast'
        server = dict(base_url='https://invalid/lease', provider='vast', generation=13, expires=time.time()+180)
        w.TRANSLATE_URL = server['base_url']+'/ollama/api/generate'
        self.job['_cloud_generation'] = 13
        w._CONTROL = SimpleNamespace(unsafe=threading.Event(), server=server)
        with self.db as db:
            db.execute("CREATE TABLE cloud_leases(generation,phase,stop,health_error,job,plan,last_checked)")
            db.execute("INSERT INTO cloud_leases VALUES (13,'leased',0,NULL,1,?,?)",
                       (json.dumps(dict(limit='0.5',provider='vast')), time.time()))
            w.cloud_lease.put(db,'cloud_heartbeat',str(time.time()))
            w.cloud_lease.put(db,w.cloud_lease.KEY,json.dumps(dict(price=.4,quoted_price=.4)))
        with patch('gpu_policy.require_cloud_gpu',side_effect=lambda u,r,*a,**kw:r):
            self.translate(rows(1))
            self.claim(2)
            with self.db as db:
                db.execute("UPDATE cloud_leases SET job=2")
            self.translate(rows(1))
            self.assertFalse(self.sender.called)
            for column,value in [('generation',14),('stop',1),('health_error','failed'),('job',3),('phase','ready')]:
                with self.db as db:
                    old = db.execute('SELECT '+column+' FROM cloud_leases').fetchone()[0]
                    db.execute('UPDATE cloud_leases SET '+column+'=?',(value,))
                with self.assertRaisesRegex(RuntimeError,'Molnsessionen'):
                    self.translate(rows(1))
                with self.db as db:
                    db.execute('UPDATE cloud_leases SET '+column+'=?',(old,))
            server['expires'] = time.time()+30
            with self.assertRaisesRegex(RuntimeError,'Molnsessionen'):
                self.translate(rows(1))
            server['expires'] = time.time()+300
            with self.db as db:
                w.cloud_lease.put(db,w.cloud_lease.KEY,json.dumps(dict(price=.51,quoted_price=.4)))
            with self.assertRaisesRegex(RuntimeError,'Molnsessionen'):
                self.translate(rows(1))
            self.assertFalse(self.sender.called)

    def test_local_cuda_cpu_and_cloud_are_separate(self):
        self.translate(rows(1))
        self.claim(2)
        self.local.device = w.native_whisper.DEVICE_ID
        self.translate(rows(1))
        self.assertEqual(self.sender.call_count,1)
        self.claim(3)
        self.translate(rows(1))
        self.assertFalse(self.sender.called)

    def test_cancel_during_wait_and_same_job_budget(self):
        self.sender.side_effect=ConnectionRefusedError()
        def cancel(url,deadline,check,**kw):
            w.require_text_model.side_effect=RuntimeError('paused')
            check()
        self.ready.side_effect=cancel
        with self.assertRaisesRegex(RuntimeError,'paused'):
            self.translate(rows(1))
        self.assertEqual(self.sender.call_count,1)
        w.require_text_model.side_effect=None
        with self.db as db:
            db.execute("UPDATE metadata SET value='180000' WHERE key='translation_wait_ms.1'")
        self.claim(1)
        self.assertEqual(session.Session(w,self.job,'en').reserve(),0)


    def test_completed_swedish_preserves_only_interrupted_english(self):
        def english():
            sample = [dict(r, source='Une phrase.',source_language='fr') for r in rows(2)]
            with session.base(w,self.job,'en'):
                return st.translate_rows(sample,model=self.model,target_key='en',target_language='English',
                                         identify_language=lambda r:'fr',call=w.call_ollama,cancelled=lambda:None,
                                         language_basis={r['id']:'specialist' for r in sample},context_rows=sample)
        self.translate(rows(1))
        self.sender.reset_mock()
        self.fail_at=2
        with self.assertRaises(RuntimeError):
            english()
        with self.db as db:
            db.execute("UPDATE subtitle_jobs SET status='completed'")
        session.maintain(w)
        self.claim(2)
        self.fail_at=None
        english()
        self.assertEqual(self.sender.call_count,1)
        self.translate(rows(1))
        self.assertEqual(self.sender.call_count,2)

    def test_refused_translation_discards_before_repair(self):
        sample = rows(2)
        decision = {'verified_local_languages': {'0': 'en', '1': 'en'}}
        with (patch.object(w, 'source_audit_language_context', return_value=decision),
              patch.object(w, 'alternative_translators', return_value=[]),
              patch.object(w, 'SPECIALIST_TRANSLATION_MODEL', self.model),
              patch.object(w, 'restore_source_punctuation'),
              patch.object(w, 'review_and_save_translation', side_effect=w.SourceQualityError('refused')),
              patch.object(w, 'refused_translations', side_effect=RuntimeError('repair'))):
            with self.assertRaisesRegex(RuntimeError,'repair'):
                w.translate_and_review(self.job,sample)
            self.claim(2)
            with session.base(w,self.job,'sv'):
                w.translate(self.job,sample)
            self.assertEqual(self.sender.call_count,2)
