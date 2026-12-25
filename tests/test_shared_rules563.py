from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, MagicMock, patch
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('ai','app')]
import cloud_full_track
import language_readers as catalog
import specialist_reread as reread
import reader_reuse as reuse
import word_check as words
import load_policy
import parakeet_process
import worker

G = 1024**3
CUDA = dict(device_free_bytes=3*G, device_total_bytes=12*G)
GROUP = dict(current_bytes=4*G, limit_bytes=9*G, anon_bytes=3*G, file_bytes=G,
             inactive_file_bytes=0, available_bytes=4*G, oom=0, oom_kill=0)


class SharedRules(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for obj, key, value in ((reuse, 'MODE', {'gap','retry'}),
                                (reuse, 'pressure', lambda: (0,0,0,0,0)), (reuse, 'budget_ok', lambda: True),
                                (parakeet_process, 'owner_memory', lambda: dict(GROUP)),
                                (parakeet_process, 'whisper_cuda_memory', lambda: dict(CUDA))):
            stack.enter_context(patch.object(obj, key, value))

    def test_only_norwegian_uses_nb_even_if_wrong_reader_received(self):
        for language in (*catalog.READERS, 'unknown', None):
            for variant in ('no', 'nn'):
                region = dict(reader=catalog.reader_for(variant), language=language)
                if variant == language:
                    catalog.validate_reader(region)
                else:
                    with self.assertRaises(ValueError):
                        catalog.validate_reader(region)
                if language not in ('no','nn'):
                    self.assertFalse(reuse.eligible(dict(region['reader'],language=language)))
        for reader in (*catalog.READERS.values(), catalog.GENERALIST):
            if reader['kind'] in ('whisper','generalist'):
                for name in (reader['id'],reader['name']):
                    self.assertEqual(words.family(name),'whisper', name)
            self.assertEqual(reuse.eligible(reader),reader['kind']=='whisper' and not reader.get('timing'))

    def test_local_handoff_in_every_supported_language_and_media_class(self):
        for language, reader in catalog.READERS.items():
            if not reuse.eligible(reader):
                continue
            for device, backend in [('cpu','cpu'),('nvidia-cuda','cuda')]:
                for index, kind in enumerate(('movie','episode','extra'),1):
                    job, plan = dict(id=index,media_type=kind), {}
                    models = worker.SequentialASRModels(None)
                    opts = dict(device=backend, compute_type='int8' if backend=='cpu' else 'float16')
                    model = SimpleNamespace(model=SimpleNamespace(device=backend))
                    with self.subTest(language=language,device=device,kind=kind), \
                            patch.object(reuse,'revision',return_value='e'*40), \
                            reuse.window(models,'retry',job,device,plan):
                        with reuse.attempt(models,'retry',job,reader):
                            models.active = model
                            models.active_settings = ((reuse.model_path(reader),), opts)
                        reuse.offer(models,'retry',reader)
                        reuse.received(models)
                        self.assertEqual(plan['model_reuse']['transitions'][0]['outcome'],'done')

    def cloud(self, language='fr', *, change=None, receive=True, receiver=None, finish=False):
        job, plan = dict(id=19), {}
        reader = catalog.reader_for(language)
        models = worker.SequentialASRModels(worker.RemoteCloudWhisperModel('unused','test'))
        service = SimpleNamespace(whisper_arguments=lambda: dict(compute_type='float16'))
        release = Mock()
        name = reader['id' if reader.get('cloud_reader') else 'name']
        def response(loaded):
            child = cloud_full_track.weight_owner(service,name,loaded)
            if change:
                change(child, loaded)
            model = models.create_whisper(reader['name'])
            model.measured_response(dict(device='cuda',weight_owner=child,weight_perf=dict(loaded=loaded,load_ms=0)))
        with reuse.window(models,'gap',job,'cloud-provider',plan):
            with reuse.attempt(models,'gap',job,reader):
                response(True)
            reuse.release_cloud(release,models)
            if receive:
                reuse.offer(models,'gap',receiver or reader)
                response(False)
                reuse.received(models)
                if finish:
                    reuse.finish_batch(release,models)
        return plan['model_reuse']['transitions'][0], release.release_cloud_gpu_memory

    def test_cloud_handoff_proves_same_cuda_instance_with_its_own_memory(self):
        with patch.object(reuse,'budget_ok',side_effect=AssertionError('local budget used for cloud')):
            for language in ('sv','no','nn','it','fr','de','da','es','hi','ru'):
                with self.subTest(language=language):
                    record,release = self.cloud(language)
                    self.assertEqual(record['outcome'],'done')
                    release.assert_called_once()
            record,release = self.cloud(finish=True)
            self.assertEqual(record['outcome'],'done')
            release.assert_called_once()

    def test_low_or_missing_device_budget_releases_immediately(self):
        for field in ('cuda','cgroup_after'):
            record,release = self.cloud(change=lambda data,first: data['memory'].pop(field))
            self.assertEqual(record['reason'],'budget')
            release.assert_called_once()
        self.assertFalse(load_policy.cuda_margin(dict(CUDA,device_free_bytes=G)))
        self.assertFalse(load_policy.gpu_budget(dict(cuda=CUDA,cgroup_after=dict(GROUP,oom_kill=1))))

    def test_no_receiver_switch_restart_or_competing_request(self):
        for options in (dict(receive=False),dict(receiver=catalog.reader_for('de'))):
            record, release = self.cloud(**options)
            self.assertNotEqual(record['outcome'],'done')
            release.assert_called_once()
        for change in (dict(uses=3),dict(instance='x'*32),dict(precision='int8')):
            record,_ = self.cloud(change=lambda data,first: None if first else data.update(change))
            self.assertEqual(record['outcome'],'rejected')

    def test_service_requires_gpu_proof_on_both_gpu_routes(self):
        reader = catalog.PARAKEET
        data = dict(schema='subsynq.service_perf/1',service='qwen-asr',route='/specialist/parakeet-en-v2',
                    mode='resident',device='cuda',instance='test',seq=2,process_start=False,
                    models=[dict(owner='resident',model='parakeet_en_v2',uses=1,event='load')],
                    memory=dict(cgroup_after=GROUP,cuda=CUDA))
        for device, remote in (('cloud-provider',True),('nvidia-cuda',False)):
            backend = load_policy.backend(device,remote)
            offer = load_policy.offer(load_policy.proof(data),1,1,reader,reader,backend,None)
            self.assertTrue(offer)
            next_call = dict(data,seq=3,models=[dict(data['models'][0],event='reuse',uses=2)])
            self.assertTrue(load_policy.received(offer,load_policy.proof(next_call),1,1,reader,backend))
            broken = dict(data,memory=dict(cgroup_after=GROUP))
            self.assertFalse(load_policy.offer(load_policy.proof(broken),1,1,reader,reader,backend,99*G))

    def test_local_witness_never_accepts_a_cpu_fallback(self):
        fake = MagicMock()
        fake.native_whisper.load_model.return_value.model.device='cpu'
        with self.assertRaises(words.GpuUnverified):
            reread.load_witness(fake,words.LOCAL_GPU)
        fake.reread_whisper.assert_not_called()
        fake.native_whisper.load_model.assert_called_once_with('large-v2','cuda')

    def test_cloud_reread_refuses_a_lost_session(self):
        fake = Mock()
        fake.cloud_base_url.return_value = None
        with self.assertRaises(RuntimeError):
            reread.load_witness(fake,'cloud-provider')
        fake.reread_whisper.assert_not_called()

    def test_device_and_session_must_match(self):
        for device,remote in [('cpu',True),('nvidia-cuda',True),('cloud-provider',False),
                              ('cloud-cpu-provider',True),('unknown',False)]:
            self.assertIsNone(load_policy.backend(device,remote))
        with patch.object(reuse,'monotonic',return_value=10**14):
            record,release = self.cloud()
            self.assertEqual(record['budget_check'],'stale')
            release.assert_called_once()

    def test_same_repository_and_language_are_required(self):
        for lang in ('de','sv','fr','nn','it','ja','ta','zh','yue','en'):
            reader = catalog.reader_for(lang)
            self.assertFalse(reuse.eligible(dict(reader,name=catalog.reader_for('no')['name'],
                                                 language='es' if lang=='nn' else lang)))
            self.assertEqual(words.family(reader['id']),words.family(reader['name']))


class CudaMemory(unittest.TestCase):
    def test_borrow_existing_context_on_another_thread_and_restore_it(self):
        from concurrent.futures import ThreadPoolExecutor
        driver = Mock()
        def state(device,flags,active):
            active._obj.value = 1
            return 0
        def read(free,total):
            free._obj.value, total._obj.value = 3*G,12*G
            return 0
        driver.cuDevicePrimaryCtxGetState.side_effect = state
        driver.cuDevicePrimaryCtxRetain.return_value = driver.cuCtxPushCurrent_v2.return_value = 0
        driver.cuMemGetInfo_v2.side_effect = read
        with patch('ctypes.CDLL',return_value=driver), ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(pool.submit(parakeet_process.whisper_cuda_memory).result(), CUDA)
            driver.cuMemGetInfo_v2.side_effect = OSError()
            self.assertEqual(pool.submit(parakeet_process.whisper_cuda_memory).result(), {})
            driver.cuDevicePrimaryCtxGetState.side_effect = None
            driver.cuDevicePrimaryCtxGetState.return_value = 1
            self.assertEqual(pool.submit(parakeet_process.whisper_cuda_memory).result(), {})
        self.assertEqual(driver.cuCtxPopCurrent_v2.call_count,2)
        self.assertEqual(driver.cuDevicePrimaryCtxRelease_v2.call_count,2)
        self.assertEqual(driver.cuDevicePrimaryCtxRetain.call_count,2)
