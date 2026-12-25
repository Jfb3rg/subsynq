import unittest
from types import SimpleNamespace

import generalist_reader


def reading(language='en'):
    return {'text': 'I do not agree', 'generalist_language_items': True, 'retime_required': True,
            'items': [{'text': 'I', 'start': 0., 'end': .2, 'language': language},
                      {'text': 'do', 'start': .2, 'end': .4, 'language': language},
                      {'text': 'not', 'start': .4, 'end': .5, 'language': language,
                       'time_conflict': {'raw_start': .38, 'raw_end': .5}},
                      {'text': 'agree', 'start': .5, 'end': .9, 'language': language}],
            'raw_items': [{'text': 'not', 'start': .38, 'end': .5, 'language': language}],
            'timing_conflicts': [{'text': 'not', 'raw_start': .38, 'raw_end': .5, 'bounded_start': .4, 'bounded_end': .5}]}


class Models:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def qwen(self, function, *args):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def release_whisper(self): pass
    def release_qwen(self): pass


def worker():
    return SimpleNamespace(qwen_forced_align=object(), ctc_align_tamil=object(), check_cancelled=lambda *a: None,
                           update_job=lambda *a, **k: None, release_cloud_gpu_memory=lambda: None)


REGION = {'start': 10., 'end': 11., 'language': 'en', 'generalist': True, 'reader': {'id': 'g'}}
MEASURED = {'device': 'cpu', 'items': [{'text': 'I', 'start': .0, 'end': .18}, {'text': 'do', 'start': .2, 'end': .36},
                                       {'text': 'not', 'start': .37, 'end': .5}, {'text': 'agree', 'start': .52, 'end': .9}]}


class RemeasureTest(unittest.TestCase):
    def test_unaffected_reading_makes_no_call(self):
        models, plain = Models(MEASURED), {'text': 'hej', 'items': []}
        self.assertIs(generalist_reader.remeasure(worker(), {'id': 1}, models, 'cpu', REGION, 'c.wav', plain), plain)
        self.assertEqual(models.calls, 0)

    def test_measured_words_replace_bounded_times_and_keep_raw_evidence(self):
        job, models = {'id': 1}, Models(MEASURED)
        result = generalist_reader.remeasure(worker(), job, models, 'cpu', REGION, 'c.wav', reading(), now=5.)
        self.assertEqual(models.calls, 1)
        self.assertEqual([i['text'] for i in result['items']], ['I', 'do', 'not', 'agree'])
        self.assertEqual(result['items'][2]['start'], .37)
        self.assertEqual(result['raw_items'], reading()['raw_items'])
        self.assertEqual(result['timing_conflicts'], reading()['timing_conflicts'])
        self.assertNotIn('retime_required', result)
        self.assertEqual(job['language_reader_plan']['generalist_remeasures'][0]['status'], 'measured')

    def check_unresolved(self, result_or_error, reason, language='en', device='cpu'):
        job, original = {'id': 1}, reading(language)
        result = generalist_reader.remeasure(worker(), job, Models(result_or_error), device, REGION, 'c.wav', original, now=7.)
        self.assertEqual(result['items'], original['items'])
        self.assertTrue(result['retime_required'])
        issue, = job['language_reader_plan']['unresolved']
        self.assertEqual((issue['status'], issue['at']), ('unresolved', 7.))
        self.assertIn(issue['reason'], (reason,) if isinstance(reason, str) else reason)

    def test_unsupported_language_is_timed_unresolved_issue(self):
        self.check_unresolved(MEASURED, 'no_supported_aligner', language='xx')

    def test_native_and_cloud_require_actual_cuda_for_remeasurement(self):
        for device in ('nvidia-cuda', 'cloud-vast'):
            result = generalist_reader.remeasure(worker(), {'id': 1}, Models(dict(MEASURED, device='cuda')),
                                              device, REGION, 'c.wav', reading())
            self.assertEqual(result['remeasure']['status'], 'measured')
            self.check_unresolved(MEASURED, 'device_unverified', device=device)

    def test_other_device_is_no_silent_fallback(self):
        self.check_unresolved({**MEASURED, 'device': 'cuda'}, 'device_unverified')
        self.check_unresolved({'items': MEASURED['items']}, 'device_unverified')

    def test_different_words_or_overlap_or_error_are_not_guessed(self):
        self.check_unresolved({**MEASURED, 'items': MEASURED['items'][:3]}, ('words_differ', 'aligner_error'))      # source_items may refuse first
        bad = [dict(i) for i in MEASURED['items']]
        bad[2]['start'] = .3
        self.check_unresolved({**MEASURED, 'items': bad}, 'aligner_overlap')
        self.check_unresolved(RuntimeError('down'), 'aligner_error')


if __name__ == '__main__':
    unittest.main()
