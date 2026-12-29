from pipeline_profiles import classic_pipeline
import io
import json
import sys
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0, '/ai')
import worker


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class OllamaConnectionTests(unittest.TestCase):
    @classic_pipeline
    def test_http_model_error_is_not_retried_45_times(self):
        error = urllib.error.HTTPError('http://model', 500, 'failed', {},
                                       io.BytesIO(b'{"error":"runner timed out"}'))
        with patch.object(worker.urllib.request, 'urlopen', side_effect=error) as opening, \
                patch.object(worker.time, 'sleep') as sleeping:
            with self.assertRaisesRegex(RuntimeError, 'HTTP 500.*runner timed out'):
                worker.call_ollama({'model': 'test'})
        opening.assert_called_once()
        sleeping.assert_not_called()

    def crash(self, text='llama runner process has terminated: exit status 2'):
        return urllib.error.HTTPError('http://model', 500, 'failed', {}, io.BytesIO(json.dumps({'error': text}).encode()))

    @classic_pipeline
    def test_a_crashed_model_runner_is_asked_again(self):

        answer = Response(json.dumps({'model': 'test', 'done': True, 'done_reason': 'stop', 'response': 'Hej.'}).encode())
        with patch.object(worker.urllib.request, 'urlopen', side_effect=[self.crash(), answer]) as opening, patch.object(worker.time, 'sleep') as sleeping:
            result = worker.call_ollama({'model': 'test'})
        self.assertEqual(result['response'], 'Hej.')
        self.assertEqual(opening.call_count, 2)
        sleeping.assert_called_once_with(5)

    @classic_pipeline
    def test_the_other_runner_crash_wordings_are_asked_again_too(self):
        for text in ('an error was encountered while running the model: llama runner process no longer running: 2', 'model runner terminated unexpectedly'):
            answer = Response(json.dumps({'model': 'test', 'done': True, 'done_reason': 'stop', 'response': 'Hej.'}).encode())
            with self.subTest(text=text), patch.object(worker.urllib.request, 'urlopen', side_effect=[self.crash(text), answer]) as opening, \
                    patch.object(worker.time, 'sleep'):
                self.assertEqual(worker.call_ollama({'model': 'test'})['response'], 'Hej.')
            self.assertEqual(opening.call_count, 2)

    @classic_pipeline
    def test_a_runner_that_keeps_crashing_stops_after_three_attempts_with_its_own_message(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=[self.crash(), self.crash(), self.crash()]) as opening, \
                patch.object(worker.time, 'sleep') as sleeping:
            with self.assertRaisesRegex(RuntimeError, 'HTTP 500.*runner process has terminated.*Tekniskt modellfel'):
                worker.call_ollama({'model': 'test'})
        self.assertEqual(opening.call_count, 3)
        self.assertEqual([call.args[0] for call in sleeping.call_args_list], [5, 10])

    @classic_pipeline
    def test_a_crash_is_not_asked_again_once_the_job_is_cancelled(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=[self.crash()]) as opening, patch.object(worker.time, 'sleep'), \
                patch.object(worker.MODEL_JOB, 'job_id', 5, create=True), patch.object(worker.MODEL_JOB, 'active_model', None, create=True), \
                patch.object(worker.MODEL_JOB, 'used', False, create=True), patch.object(worker, 'check_cancelled', side_effect=[None, None, worker.JobCancelled('stop')]), \
                patch.object(worker, 'require_active_model'):
            with self.assertRaises(worker.JobCancelled):
                worker.call_ollama({'model': 'test'})
        self.assertEqual(opening.call_count, 1)

    @classic_pipeline
    def test_transport_refusal_has_only_three_attempts(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=
                          urllib.error.URLError(ConnectionRefusedError('refused'))) as opening, \
                patch.object(worker.time, 'sleep') as sleeping:
            with self.assertRaises(RuntimeError):
                worker.call_ollama({'model': 'test'})
        self.assertEqual(opening.call_count, 3)
        self.assertEqual(sleeping.call_count, 2)

    @classic_pipeline
    def test_timeout_does_not_repeat_expensive_inference(self):
        for error in (TimeoutError(), urllib.error.URLError(TimeoutError())):
            with self.subTest(error=error), \
                    patch.object(worker.urllib.request, 'urlopen', side_effect=error) as opening, \
                    patch.object(worker.time, 'sleep') as sleeping:
                with self.assertRaises(RuntimeError):
                    worker.call_ollama({'model': 'test'})
                opening.assert_called_once()
                sleeping.assert_not_called()

    def test_normal_unload_is_success_not_spurious_warning(self):
        result = {'done': True, 'done_reason': 'unload'}
        with patch.object(worker.urllib.request, 'urlopen', return_value=Response(json.dumps(result).encode())):
            self.assertEqual(worker.call_ollama({'model': 'test', 'keep_alive': 0}), result)

    def test_unload_response_is_not_accepted_as_generated_translation(self):
        with patch.object(worker.urllib.request, 'urlopen', return_value=Response(
                b'{"done":true,"done_reason":"unload"}')):
            with self.assertRaises(RuntimeError):
                worker.call_ollama({'model': 'test', 'prompt': 'translate'})

    @classic_pipeline
    def test_cancelled_job_does_not_start_model_request(self):
        with patch.object(worker.MODEL_JOB, 'job_id', 99, create=True), \
                patch.object(worker, 'check_cancelled', side_effect=worker.JobCancelled('stop')), \
                patch.object(worker.urllib.request, 'urlopen') as opening:
            with self.assertRaises(worker.JobCancelled):
                worker.call_ollama({'model': 'test'})
        opening.assert_not_called()

    @classic_pipeline
    def test_cancellation_is_checked_after_response_before_accepting_it(self):
        with patch.object(worker.MODEL_JOB, 'job_id', 99, create=True), \
                patch.object(worker, 'check_cancelled', side_effect=[None, worker.JobCancelled('stop')]), \
                patch.object(worker.urllib.request, 'urlopen', return_value=Response(
                    b'{"done":true,"model":"test","done_reason":"stop","response":"text"}')):
            with self.assertRaises(worker.JobCancelled):
                worker.call_ollama({'model': 'test'})

    @classic_pipeline
    def test_cancelled_job_with_http_failure_is_cancelled_not_quality_failed(self):
        error = urllib.error.HTTPError('http://model', 500, 'failed', {}, io.BytesIO(b'{}'))
        with patch.object(worker.MODEL_JOB, 'job_id', 99, create=True), \
                patch.object(worker, 'check_cancelled', side_effect=[None, worker.JobCancelled('stop')]), \
                patch.object(worker.urllib.request, 'urlopen', side_effect=error):
            with self.assertRaises(worker.JobCancelled):
                worker.call_ollama({'model': 'test'})


if __name__ == '__main__':
    unittest.main()
