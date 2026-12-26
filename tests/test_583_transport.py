"""Use the worker's real retry loop with no network or model."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

import pair_client
import service_pair
import worker


def error(code, message='error'):
    body = io.BytesIO(json.dumps(dict(error=message)).encode())
    return urllib.error.HTTPError('http://invalid',code,'test',{},body)


class Retry(unittest.TestCase):
    def setUp(self):
        self.w = SimpleNamespace(MODEL_JOB=SimpleNamespace(job_id=7,device='cpu',attempt=1,phase='asr'),
                                 check_cancelled=Mock())
        self.session = pair_client.SerialReads(self.w,'identify','cpu')
        self.req = urllib.request.Request('http://invalid/identify', data=b'clip')
        self.req.add_header(service_pair.HEADER, 's1.test')
        self.req._series_retry = self.session.prepare_retry
        self.headers = []

    def run_reads(self,*results):
        responses = iter(results)
        def read(request, timeout):
            self.headers.append(request.get_header(service_pair.HEADER.capitalize()))
            result = next(responses)
            if isinstance(result,Exception):
                raise result
            return io.BytesIO(result)
        with patch.object(urllib.request,'urlopen',side_effect=read):
            return worker.qwen_request_json(self.req,attempts=3,retry_delay=0)

    def test_transient_retry_normal_and_no_more_than_three(self):
        self.assertEqual(self.run_reads(error(503),TimeoutError(),b'{"status":"ok"}'),dict(status='ok'))
        self.assertEqual(self.headers,['s1.test',None,None])
        self.assertEqual(self.w.check_cancelled.call_count,2)

    def test_permanent_error_never_replayed(self):
        with self.assertRaisesRegex(RuntimeError,'HTTP 500'):
            self.run_reads(error(500))
        self.assertEqual(self.headers,['s1.test'])

    def test_child_timeout_only_once(self):
        message = 'Qwen-processen tog för lång tid och avbröts.'
        with self.assertRaisesRegex(RuntimeError,'HTTP 500'):
            self.run_reads(error(500,message),error(500,message))
        self.assertEqual(self.headers,['s1.test',None])

    def test_cancel_before_retry(self):
        self.w.check_cancelled.side_effect = worker.JobCancelled()
        with self.assertRaises(worker.JobCancelled):
            self.run_reads(error(503))
        self.assertEqual(self.headers,['s1.test'])

    def test_release_tolerates_15_second_restart(self):
        self.session.server = 'a'*32
        self.session.outstanding = True
        self.w.QWEN_ASR_URL = 'http://invalid'
        self.w.qwen_request_json = worker.qwen_request_json
        ack = dict(pair_server='b'*32,pair_active=False,model_loaded=False,status='ready')
        self.w.qwen_health = Mock(return_value=ack)
        elapsed = 0
        def wait(seconds):
            nonlocal elapsed
            elapsed += seconds
        def respond(req,timeout):
            if elapsed < 15:
                raise ConnectionRefusedError()
            return io.BytesIO(json.dumps(ack).encode())
        with patch.object(urllib.request,'urlopen',side_effect=respond), patch.object(worker.time,'sleep',wait):
            self.session.close_pending()
        self.assertEqual(elapsed,20)
        self.assertFalse(self.session.outstanding)

    def test_bootstrap_independent_of_later_thread_helper(self):
        import cloud_runtime
        source = cloud_runtime.source_file('qwen_asr_service.py')
        self.assertIn('configure_cpu(torch)',source)
        bootstrap = cloud_runtime.resident_service(source)
        self.assertNotIn('configure_cpu',bootstrap)
        self.assertIn('serve_forever',bootstrap)
