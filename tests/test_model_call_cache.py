import io
import json
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker


def request(prompt='Granska rad 5.', **options):
    return {'model': 'gemma4:12b', 'stream': False, 'keep_alive': '5m', 'prompt': prompt, 'system': 'Granska.',
            'options': {'temperature': 0, 'num_ctx': 8192, 'num_predict': 512, 'num_thread': 6, 'seed': 173, **options}}


class CallCacheTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.answers = 0

        def urlopen(message, timeout=0):
            self.sent.append(json.loads(message.data))
            self.answers += 1
            return io.BytesIO(json.dumps({'model': self.sent[-1]['model'], 'done': True, 'done_reason': 'stop', 'response': f'svar {self.answers}', 'eval_count': 7}).encode())
        self.stack = []

        def start(context):
            self.stack.append(context)
            return context.start()
        start(patch.object(worker, 'STANDARD_PIPELINE', True))
        for name, value in (('job_id', 47), ('device', 'cpu'), ('phase', 'final_review'), ('active_model', None), ('cleanup_pending', None), ('used', False)):
            start(patch.object(worker.MODEL_JOB, name, value, create=True))
        self.check = start(patch.object(worker, 'check_cancelled'))
        self.require = start(patch.object(worker, 'require_active_model'))
        start(patch.object(worker.urllib.request, 'urlopen', side_effect=urlopen))
        self.print = start(patch('builtins.print'))
        self.addCleanup(lambda: [context.stop() for context in reversed(self.stack)])
        self.addCleanup(lambda: worker._CALL_CACHE.clear())
        worker._CALL_CACHE.clear()

    def logged(self, event):
        return [json.loads(call.args[0]) for call in self.print.call_args_list
                if call.args and isinstance(call.args[0], str) and call.args[0].startswith('{') and json.loads(call.args[0]).get('event') == event]

    def test_the_same_request_in_the_same_job_is_answered_once(self):
        first = worker.call_ollama(request())
        second = worker.call_ollama(request())
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(first, second)
        self.assertEqual(second['response'], 'svar 1')

    def test_the_answer_handed_out_is_a_copy_the_caller_may_change(self):
        first = worker.call_ollama(request())
        first['response'] = 'ändrat av anroparen'
        self.assertEqual(worker.call_ollama(request())['response'], 'svar 1')

    def test_anything_that_changes_the_question_is_asked_again(self):
        worker.call_ollama(request())
        for changed in (request('Granska rad 6.'), request(seed=174), request(num_ctx=4096), {**request(), 'model': 'translategemma:12b'},
                        {**request(), 'system': 'Granska strängare.'}):
            with self.subTest(changed=json.dumps(changed)[:60]):
                before = len([sent for sent in self.sent if sent.get('keep_alive') != 0])
                worker.call_ollama(changed)
                self.assertEqual(len([sent for sent in self.sent if sent.get('keep_alive') != 0]), before + 1)

    def test_how_long_the_model_may_stay_loaded_is_not_part_of_the_question(self):
        worker.call_ollama(request())
        worker.call_ollama({**request(), 'keep_alive': '10m'})
        self.assertEqual(len(self.sent), 1)

    def test_a_sampled_request_is_never_shared_so_a_fresh_wording_stays_fresh(self):
        for sampled in (request(temperature=0.8, top_p=0.95), request(temperature=0.8, seed=11)):
            with self.subTest(options=sampled['options']['temperature']):
                before = len(self.sent)
                worker.call_ollama(sampled)
                worker.call_ollama(sampled)
                self.assertEqual(len(self.sent), before + 2)

    def test_a_request_without_a_seed_is_never_shared(self):
        no_seed = request()
        del no_seed['options']['seed']
        worker.call_ollama(no_seed)
        worker.call_ollama(no_seed)
        self.assertEqual(len(self.sent), 2)

    def test_jobs_never_share_answers(self):
        worker.call_ollama(request())
        with patch.object(worker.MODEL_JOB, 'job_id', 48, create=True):
            worker.call_ollama(request())
        self.assertEqual(len(self.sent), 2)

    def test_finishing_the_job_forgets_its_answers(self):
        worker.call_ollama(request())
        self.assertIn(47, worker._CALL_CACHE)
        worker.finish_model_job(47)
        self.assertNotIn(47, worker._CALL_CACHE)

    def test_ordinary_pipeline_and_calls_outside_a_job_are_untouched(self):
        with patch.object(worker, 'STANDARD_PIPELINE', False):
            worker.call_ollama(request())
            worker.call_ollama(request())
        self.assertEqual(len(self.sent), 2)
        worker._CALL_CACHE.clear()
        with patch.object(worker.MODEL_JOB, 'job_id', None, create=True):
            worker.call_ollama(request())
            worker.call_ollama(request())
        self.assertEqual(len(self.sent), 4)
        self.assertEqual(worker._CALL_CACHE, {})

    def test_an_unload_request_is_never_cached(self):
        worker.call_ollama({'model': 'gemma4:12b', 'keep_alive': 0})
        self.assertEqual(worker._CALL_CACHE, {})

    def test_a_cut_off_answer_is_not_kept_and_the_same_failure_follows_the_next_call(self):
        def cut(message, timeout=0):
            self.sent.append(1)
            return io.BytesIO(json.dumps({'done_reason': 'length', 'response': 'halv'}).encode())
        with patch.object(worker.urllib.request, 'urlopen', side_effect=cut):
            for _ in range(2):
                with self.assertRaises(worker.OutputTruncated):
                    worker.call_ollama(request())
        self.assertEqual(worker._CALL_CACHE, {})

    def test_a_repeated_answer_still_respects_cancellation_and_a_paused_model(self):
        worker.call_ollama(request())
        self.check.reset_mock()
        self.require.reset_mock()
        worker.call_ollama(request())
        self.check.assert_called_with(47)
        self.require.assert_called_with(name='gemma4:12b')
        self.require.side_effect = worker.JobCancelled('Gemma 4 är pausad.')
        with self.assertRaises(worker.JobCancelled):
            worker.call_ollama(request())
        self.assertEqual(len(self.sent), 1)

    def test_the_log_says_that_an_answer_was_reused_and_how_long_it_saved_without_any_text(self):
        worker.call_ollama(request('Hemlig replik som inte får loggas.'))
        worker.call_ollama(request('Hemlig replik som inte får loggas.'))
        reused = self.logged('model_cached')
        self.assertEqual(len(reused), 1)
        self.assertEqual((reused[0]['job_id'], reused[0]['phase'], reused[0]['model']), (47, 'final_review', 'gemma4:12b'))
        self.assertIn('saved_seconds', reused[0])
        self.assertNotIn('Hemlig', json.dumps(reused[0]))

    def test_a_model_switch_between_two_identical_questions_still_loads_the_right_model(self):
        worker.call_ollama(request())
        worker.call_ollama({**request(), 'model': 'translategemma:12b'})
        worker.call_ollama(request())
        sent_models = [sent.get('model') for sent in self.sent]
        self.assertEqual(sent_models, ['gemma4:12b', 'gemma4:12b', 'translategemma:12b'])
        self.assertEqual(self.sent[1].get('keep_alive'), 0)


if __name__ == '__main__':
    unittest.main()
