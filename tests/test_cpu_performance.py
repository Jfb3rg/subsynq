import json
import os
from pathlib import Path
import sqlite3
import contextlib
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path[:0] = ['/app', '/ai']
import jobs
import worker
import cpu_performance as p
import cpu_recovery as guard


class CpuTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root/'test.db'
        jobs.initialize_jobs(self.db)
        with contextlib.closing(sqlite3.connect(self.db)) as connection, connection as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
            db.execute("INSERT INTO metadata VALUES ('instance_id','test')")
            for i in [1,2]:
                db.execute("""INSERT INTO subtitle_jobs(id,media_path,media_name,status,created_at,updated_at,execution_mode)
                             VALUES (?,?,?,'queued',?,?, 'auto')""", (i, f'/tv/{i}',str(i), worker.stamp(), worker.stamp()))
        for ctx in (patch.multiple(worker,DATABASE=self.db,CONFIG=self.root,STANDARD_PIPELINE=True),
                    patch.dict(os.environ,SUBSYNQ_PIPELINE='standard',SUBSYNQ_JOB_PERFORMANCE='1')):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.addCleanup(p.finish,self.db)
        self.path = self.root/'job-performance/job-1.json'

    def status(self, value=None):
        with contextlib.closing(sqlite3.connect(self.db)) as connection, connection as db:
            if value:
                db.execute('UPDATE subtitle_jobs SET status=? WHERE id=1',(value,))
            return db.execute('SELECT status FROM subtitle_jobs WHERE id=1').fetchone()[0]

    def start(self):
        job = worker.claim_job()
        number = guard.start(self.db,job['id'])
        p.begin(self.root,self.db,job,number,'0.8.541')
        return job, number

    def test_restart_once_and_next_job(self):
        with patch.dict(os.environ,SUBSYNQ_JOB_PERFORMANCE='0'):
            self.assertEqual(self.start()[1],1)
            self.assertFalse(self.path.exists())
            self.status('verifying')
            worker.recover_interrupted_jobs()
            worker.recover_interrupted_jobs()
            self.assertEqual(self.status(),'queued')
            with patch.object(worker.cloud_session,'read_state',return_value={'state':'starting'}):
                retry,n = self.start()
            self.assertEqual((retry['execution_mode'],retry['id'],n),('cpu',1,2))
            worker.recover_interrupted_jobs()
            self.assertEqual(self.status(),'failed')
            self.assertEqual(worker.claim_job()['id'],2)

    def test_cancel_wins_and_completed_is_terminal(self):
        self.start()
        self.status('cancel_requested')
        worker.recover_interrupted_jobs()
        self.assertEqual(self.status(),'cancelled')
        self.status('completed')
        worker.recover_interrupted_jobs()
        self.assertEqual(self.status(),'completed')

    def test_writing_leaves_partial_file(self):
        self.start()
        target=self.root/'video.ai.sv.srt'
        target.write_bytes(b'partial')
        self.status('writing')
        worker.recover_interrupted_jobs()
        self.assertEqual(self.status(),'failed')
        self.assertEqual(target.read_bytes(),b'partial')

    def test_unmarked_legacy_and_deleted_jobs(self):
        for state, expected in [('transcribing','queued'),('deleting','delete_queued'),('restarting','restart_queued')]:
            self.status(state)
            worker.recover_interrupted_jobs()
            self.assertEqual(self.status(),expected)

            with contextlib.closing(sqlite3.connect(self.db)) as connection, connection as db:
                db.execute('DELETE FROM subtitle_attempts')

    def test_invalid_budget(self):
        self.start()
        with contextlib.closing(sqlite3.connect(self.db)) as connection, connection as db:
            db.execute("UPDATE metadata SET value='?' WHERE key=?", (guard.PREFIX+'1',))
        worker.recover_interrupted_jobs()
        self.assertEqual(self.status(),'failed')

    def test_snapshot_recovery_without_last_sample(self):
        self.start()
        p.change('load')
        p._active.stop.set()
        p._active = None
        worker.recover_interrupted_jobs()
        self.assertEqual(self.start()[1],2)
        self.status('completed')
        p.finish(self.db)
        items=json.loads(self.path.read_text())['attempts']
        self.assertEqual([x['outcome'] for x in items],['interrupted','completed'])
        self.assertEqual(items[0]['phase'],'load')
        self.assertEqual(self.path.stat().st_mode & 0o077,0)

    def test_meter_counts_and_bounds(self):
        self.start()
        with p.stage('asr'):
            with p.stage('load','NbAiLab/nb-whisper-large','loads'):
                for i in range(70):
                    p.review([dict(id=i%4,source='private text')])
        region=dict(reader=dict(id='nb'),start=1,end=2)
        p.window(region,0)
        p.window(region,0)
        p.window(dict(region,no_vad=True),0)
        p.ollama(dict(eval_count=4,eval_duration=3000000,response='private text'))
        p.cleanup('confirmed')
        self.status('completed')
        p.finish(self.db)
        raw=self.path.read_text()
        self.assertNotIn('private text',raw)
        a=json.loads(raw)['attempts'][0]
        self.assertEqual(len(a['events']),64)
        self.assertGreater(a['dropped'],0)
        self.assertEqual(a['elapsed_ms'],sum(a['phases'].values()))
        self.assertEqual(a['cleanup'],'confirmed')
        self.assertEqual([a['metrics'][k] for k in ('unique_rows','review_rows','nb_whisper_loads','repeated','eval_ms')],[4,70,1,1,3])

    def test_missing_memory_and_disk_failure(self):
        self.assertEqual(p.memory(self.root,self.root/'missing'),{})
        self.start()
        old=self.path.read_bytes()
        with patch.object(p.os,'replace',side_effect=OSError):
            with p.stage('decode'):
                p.add('loads')
            self.assertEqual(self.path.read_bytes(),old)
            with self.assertRaisesRegex(ValueError,'original'):
                with p.stage('load'):
                    raise ValueError('original')
        self.assertEqual(self.status(),'transcribing')

    def test_same_calls_with_and_without_meter(self):
        def exercise():
            fake=Mock()
            fake.model=Mock()
            with patch.object(worker,'WhisperModel',return_value=fake) as make:
                manager=worker.SequentialASRModels(None)
                for _ in range(2):
                    manager.create_whisper('nb-whisper',reuse=True)
                manager.close()
                return make.call_args_list, fake.model.unload_model.call_count
        before=exercise()
        self.start()
        self.assertEqual(exercise(),before)
        self.assertEqual(p._active.a['metrics']['reuses'],1)


    def test_real_process_kill_and_retry(self):
        import subprocess
        import job_performance as view
        job=worker.claim_job()
        self.assertEqual(guard.start(self.db,1),1)
        script = """
import sys,os,time,json
sys.path[:0]=['/ai','/app']
import cpu_performance as p
from pathlib import Path
base=Path(sys.argv[1])
p.begin(base,base/'test.db',json.loads(sys.argv[2]),1,'0.8.541')
p.change('load')
print('ready',flush=True)
time.sleep(20)
"""
        with subprocess.Popen([sys.executable,'-B','-c',script,str(self.root),json.dumps(job)],
                              stdout=subprocess.PIPE) as child:
            try:
                self.assertEqual(child.stdout.readline(),b'ready\n')
            finally:
                child.kill()
                child.wait(timeout=5)
        worker.recover_interrupted_jobs()
        retry,n=self.start()
        self.assertEqual(n,2)
        self.status('completed')
        p.finish(self.db)
        data=view.load(self.root,retry,'test')
        self.assertEqual(data['attempts'][0]['outcome'],'interrupted')
        self.assertEqual(data['attempts'][0]['phase'],'load')
        self.assertIn('Prestanda',view.render(data,retry))

    def test_no_first_snapshot_and_final_db_failure(self):
        import job_performance as view
        job=worker.claim_job()
        guard.start(self.db,1)
        worker.recover_interrupted_jobs()
        retry,n=self.start()
        with patch.object(p.sqlite3,'connect',side_effect=sqlite3.OperationalError):
            p.finish(self.db)
        data=view.load(self.root,retry,'test')
        self.assertEqual(data['attempts'][0]['number'],2)
        self.assertEqual(data['attempts'][0]['outcome'],'unknown')

    def test_same_srt_and_ollama_output(self):
        media = self.root/'test.mkv'
        media.write_bytes(b'synthetic')
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE subtitle_jobs SET media_path=? WHERE id=1", (str(media),))
        job=worker.claim_job()
        self.status('writing')
        rows=[dict(start=0.25,end=2.1,sv='Hej igen.',id=0)]
        def replay():
            output=self.root/'test.ai.sv.srt'
            with patch.object(worker,'subtitle_candidates',return_value=[output]), \
                    patch.object(worker,'update_job'), patch.object(worker,'send_ollama',return_value={'response':'Hej igen.'}) as send:
                worker.write_srt(job,self.root/'test.mkv',rows)
                reply=worker.call_ollama(dict(model='gemma',prompt='private'))
                data=output.read_bytes()
                output.unlink()
                return data,send.call_args_list,reply
        first=replay()
        p.begin(self.root,self.db,job,1,'0.8.541')
        self.assertEqual(first,replay())
        self.assertNotIn('private',self.path.read_text())

    def test_retention_does_not_remove_active_or_foreign(self):
        import copy
        self.start()
        report=json.loads(self.path.read_text())
        folder=self.path.parent
        with contextlib.closing(sqlite3.connect(self.db)) as connection, connection as db:
            for i in range(3,105):
                db.execute("""INSERT INTO subtitle_jobs(id,media_path,media_name,status,created_at,updated_at)
                           VALUES (?,?,?,'completed','2026','2026')""",(i,str(i),str(i)))
                item=copy.deepcopy(report)
                item.update(job_id=i,instance='foreign' if i==3 else 'test')
                item['attempts'][0]['outcome']='completed'
                p.write(folder/f'job-{i}.json',item)
        p.reconcile(self.root,self.db)
        self.assertTrue((folder/'job-3.json').exists())
        self.assertTrue(self.path.exists())
        self.assertFalse((folder/'job-4.json').exists())
        self.assertTrue((folder/'job-5.json').exists())

    def test_cgroup_and_unload_failures(self):
        from types import SimpleNamespace
        for key,value in dict(current='42',max='max',peak='86',events='oom 1\noom_kill 1',stat='anon 20\nfile 22').items():
            (self.root/('memory.'+key)).write_text(value)
        result=p.memory(self.root,self.root/'missing')
        self.assertEqual(result,dict(current=42,peak=86,oom=1,oom_kill=1,anon=20,file=22))
        self.start()
        self.status('cancelled')
        with patch.object(worker,'MODEL_JOB',SimpleNamespace(used=True,job_id=1)), \
                patch.object(worker,'call_ollama',side_effect=TimeoutError):
            worker.finish_model_job(1)
        p.finish(self.db)
        a=json.loads(self.path.read_text())['attempts'][0]
        self.assertEqual((a['cleanup'],a['outcome']),('failed','cancelled'))

    def test_cache_hit_and_multithreaded_metrics(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        self.start()
        request=dict(model='gemma',prompt='secret',options=dict(temperature=0,seed=10))
        with patch.object(worker,'MODEL_JOB',SimpleNamespace(job_id=1)), patch.object(worker,'_CALL_CACHE',{}), \
                patch.object(worker,'require_active_model'),patch.object(worker,'send_ollama',return_value={'done':True,'model':'gemma','done_reason':'stop','response':'ok'}) as send:
            self.assertEqual(worker.call_ollama(request),worker.call_ollama(request))
            send.assert_called_once()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda i:p.add('http'),range(40)))
        m=p._active.a['metrics']
        self.assertEqual((m['http'],m['calls'],m['cache_hits']),(40,2,1))
