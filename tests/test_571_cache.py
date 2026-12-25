import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import language_unit_cache as cache_module
from language_unit_cache import LanguageUnitCache
from model_checks import Checks

CONDITIONS = {'models': {'qwen': 'Qwen/Qwen3-ASR-1.7B'}, 'track': '0:a:0', 'whisper_revision': 'a' * 40,
              'readers': 'r1', 'decoding': 'd1'}
LINE = {'start': 2.0, 'end': 2.8, 'context_start': 0., 'context_end': 6.}
FULL_V2 = {'v2': 'Hello there.', 'v2_no_speech_prob': .12, 'v2_language': 'en', 'v2_language_probability': .91}
FAILED = 'ModelStatusUnknown: whisper-large-v2'


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def make(self, **conditions):
        return LanguageUnitCache(self.folder.name, 'abc123', 'cpu', conditions={**CONDITIONS, **conditions})

    def stored(self, item, value):
        cache = self.make()
        cache.put(item, 'evidence', value)
        cache.save()
        return self.make()

    @property
    def file(self):
        return Path(self.folder.name) / 'abc123.v2.json'


class PartialAnswerTests(Base):
    def test_a_failure_note_drops_every_large_v2_field_of_the_witness_and_keeps_qwen(self):
        partial = ({'v2': 'Hel'}, {'v2': 'Hello', 'v2_no_speech_prob': .2}, FULL_V2,
                   {'v2_no_speech_prob': .2, 'v2_language': 'en'})
        for written in partial:
            with self.subTest(written=sorted(written)):
                witness = {'qwen': '', 'qwen_language': 'English', **written, 'error': FAILED}
                saved = self.stored(LINE, {'readings': {}, 'witness': witness}).get(LINE, 'evidence')
                self.assertEqual(saved['witness'], {'qwen': '', 'qwen_language': 'English'})

    def test_a_partly_written_witness_without_a_note_is_not_complete(self):
        for missing in ('v2_no_speech_prob', 'v2_language', 'v2_language_probability'):
            with self.subTest(missing=missing):
                witness = {'qwen': 'Hello there.', **{k: v for k, v in FULL_V2.items() if k != missing}}
                saved = self.stored(LINE, {'readings': {}, 'witness': witness}).get(LINE, 'evidence')
                self.assertEqual(saved['witness'], {'qwen': 'Hello there.'})

    def test_malformed_large_v2_values_are_asked_again(self):
        for field, value in (('v2', None), ('v2', 5), ('v2_no_speech_prob', 1.5), ('v2_no_speech_prob', float('nan')),
                             ('v2_no_speech_prob', True), ('v2_language', 3), ('v2_language_probability', -.1)):
            with self.subTest(field=field, value=value):
                witness = {'qwen': 'Hello there.', **FULL_V2, field: value}
                saved = self.stored(LINE, {'readings': {}, 'witness': witness}).get(LINE, 'evidence')
                self.assertEqual(saved['witness'], {'qwen': 'Hello there.'})

    def test_complete_and_older_answers_stay_reusable(self):
        for witness in ({'qwen': 'Hello there.', 'qwen_language': 'English', **FULL_V2},
                        {'qwen': 'Hello there.', **FULL_V2, 'v2_no_speech_prob': None, 'v2_language_probability': None},
                        {'qwen': 'Hello there.', 'v2': 'Hello there.'}):      # saved before the estimate existed
            with self.subTest(witness=sorted(witness)):
                saved = self.stored(LINE, {'readings': {}, 'witness': witness}).get(LINE, 'evidence')
                self.assertEqual(saved['witness'], witness)

    def test_a_language_reading_keeps_its_earlier_steps_and_never_a_large_v2_text_next_to_a_note(self):
        cases = (({'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hi', 'error': FAILED}, {'specialist': 'Hi.', 'qwen': 'Hi.'}),
                 ({'specialist': 'Hi.', 'qwen': 'Hi.', 'error': FAILED}, {'specialist': 'Hi.', 'qwen': 'Hi.'}),
                 ({'specialist': 'Hi.', 'error': 'HTTP 500'}, {'specialist': 'Hi.'}),
                 ({'error': 'HTTP 500'}, {}),
                 ({'qwen': 'Hi.', 'v2': 'Hi.'}, {}),                                     # no basis: both asked again
                 ({'specialist': 'Hi.', 'v2': 'Hi.'}, {'specialist': 'Hi.'}),
                 ({'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hi.', 'v2_language': 'en'}, {'specialist': 'Hi.', 'qwen': 'Hi.'}),
                 ({'specialist': 'Hi.', 'qwen': None, 'v2': 'Hi.'}, {'specialist': 'Hi.'}),
                 ({'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hi.'}, {'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hi.'}))
        for written, expected in cases:
            with self.subTest(written=written):
                saved = self.stored(LINE, {'readings': {'en': written}, 'witness': None}).get(LINE, 'evidence')
                self.assertEqual(saved['readings'], {'en': expected})

    def test_the_note_stays_on_disk_and_reading_rewrites_nothing(self):
        self.stored(LINE, {'readings': {'en': {'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hi', 'error': FAILED}},
                           'witness': {'qwen': '', 'v2': 'Hel', 'error': FAILED}})
        before = self.file.read_bytes()
        cache = self.make()
        cache.get(LINE, 'evidence')
        cache.get(LINE, 'evidence', allowed=['en'])
        self.assertEqual(self.file.read_bytes(), before)
        cache.save()                                     # a save without new work keeps the notes as they were
        raw = json.loads(self.file.read_text())['partitions'][cache.partition]['entries']
        self.assertEqual(raw[cache_module.key(LINE, 'evidence')]['evidence']['witness']['error'], FAILED)

    def test_a_hit_is_a_copy(self):
        cache = self.stored(LINE, {'readings': {'en': {'specialist': 'Hi.', 'qwen': 'Hi.'}}, 'witness': {'qwen': ''}})
        first = cache.get(LINE, 'evidence')
        first['readings']['en']['v2'] = 'changed'
        first['witness']['v2'] = 'changed'
        self.assertEqual(cache.get(LINE, 'evidence'), {'readings': {'en': {'specialist': 'Hi.', 'qwen': 'Hi.'}},
                                                       'witness': {'qwen': ''}})

    def test_failed_verdicts_and_unknown_identity_are_still_misses(self):
        cache = self.make()
        cache.put(LINE, 'whisper', {'language': 'en', 'probability': .5, 'error': FAILED})
        cache.save()
        self.assertIsNone(self.make().get(LINE, 'whisper'))
        self.stored(LINE, {'readings': {'en': {'specialist': 'Hi.'}}, 'witness': None})
        self.assertIsNone(self.make(whisper_revision=None).get(LINE, 'evidence'))
        self.assertIsNone(self.make(track='0:a:1').get(LINE, 'evidence'))


class WriteBackTests(Base):
    def test_readings_of_languages_not_allowed_today_and_the_witness_survive_a_write_back(self):
        witness = {'qwen': 'Hallo.', **FULL_V2}
        self.stored(LINE, {'readings': {'de': {'specialist': 'Hallo.', 'qwen': 'Hallo.', 'v2': 'Hallo.'}}, 'witness': witness})
        cache = self.make()
        french = cache.get(LINE, 'evidence', allowed=['fr'])
        self.assertEqual(french['readings'], {})
        french['readings']['fr'] = {'specialist': 'Salut.'}
        cache.put(LINE, 'evidence', {'readings': french['readings'], 'witness': None})
        cache.save()
        again = self.make()
        self.assertEqual(again.get(LINE, 'evidence', allowed=['fr'])['readings'], {'fr': {'specialist': 'Salut.'}})
        self.assertEqual(again.get(LINE, 'evidence', allowed=['de'])['readings']['de']['v2'], 'Hallo.')
        self.assertEqual(again.get(LINE, 'evidence')['witness'], witness)

    def test_a_new_reading_of_the_same_language_replaces_the_old_one(self):
        self.stored(LINE, {'readings': {'en': {'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hel', 'error': FAILED}},
                           'witness': {'qwen': '', 'error': FAILED}})
        cache = self.make()
        cache.put(LINE, 'evidence', {'readings': {'en': {'specialist': 'Hi.', 'qwen': 'Hi.', 'v2': 'Hi.'}},
                                     'witness': {'qwen': '', **FULL_V2}})
        cache.save()
        raw = json.loads(self.file.read_text())['partitions'][cache.partition]['entries'][cache_module.key(LINE, 'evidence')]
        self.assertNotIn('error', raw['evidence']['readings']['en'])
        self.assertEqual(self.make().get(LINE, 'evidence')['witness'], {'qwen': '', **FULL_V2})

    def test_a_malformed_old_entry_is_replaced_not_merged(self):
        self.stored(LINE, {'readings': {'de': {'specialist': 'Hallo.'}}, 'witness': None})
        cache = self.make()
        cache.entries[cache_module.key(LINE, 'evidence')]['evidence']['readings']['xx'] = 'not a reading'
        cache.put(LINE, 'evidence', {'readings': {'fr': {'specialist': 'Salut.'}}, 'witness': None})
        self.assertEqual(cache.get(LINE, 'evidence')['readings'], {'fr': {'specialist': 'Salut.'}})


class Worker:
    QWEN_LANGUAGE_HINTS = {'en': 'English'}
    QWEN_TO_WHISPER = {'english': 'en'}

    class JobCancelled(Exception):
        pass

    def check_cancelled(self, job_id):
        pass

    def update_job(self, *args, **kwargs):
        pass

    def release_cloud_gpu_memory(self):
        pass

    def trim_cpu_allocator(self):
        pass

    def qwen_identify(self, *args):
        raise AssertionError('only called through models.qwen')

    def read_language_region(self, *args, **kwargs):
        raise AssertionError('no specialist is needed in these clips')


class Models:
    def __init__(self):
        self.qwen_calls = 0

    def qwen(self, request, clip, hint):
        self.qwen_calls += 1
        return {'text': '', 'language': None}

    def release_whisper(self):
        pass

    def release_qwen(self):
        pass


class Witness:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def transcribe(self, path, language=None, **options):
        self.calls.append((Path(path).name, language))
        if self.fail:
            raise RuntimeError('large-v2 could not run')
        return ([SimpleNamespace(text=' Hello there.', no_speech_prob=.12)],
                SimpleNamespace(language='en', language_probability=.5))


def unit(start, end, probability):
    return {'start': start, 'end': end, 'context_start': start, 'context_end': end, 'status': 'unresolved',
            'language': None, 'vad_speech': False, 'strict_vad_speech': False,
            'whisper': {'language': 'en', 'probability': probability}, 'third': {}}


class RouteTests(Base):

    def setUp(self):
        super().setUp()
        import reader_language_evidence as route
        self.route = route
        self.units = [unit(96.26, 108.26, .501), unit(108.26, 117.0, .364)]

    def run_route(self, witness_model):
        cache = self.make()
        entries = [self.route.build_entry(u, str(i), Path(self.folder.name), {'en'}, cache) for i, u in enumerate(self.units)]
        models = Models()
        with patch.object(self.route.specialist_reread, 'load_witness', return_value=witness_model), \
                patch.object(self.route.specialist_reread, 'unload_witness'):
            self.route.gather(Worker(), {'id': 1}, {}, models, 'cpu', Path(self.folder.name) / 'audio.wav', entries,
                              cache, lambda *args: None, lambda label: None, Checks({}, 'cpu'))
        return entries, models

    def seed(self, witness):
        cache = self.make()
        for u in self.units:
            cache.put(u, 'evidence', {'readings': {}, 'witness': dict(witness)})
        cache.save()

    def test_the_old_176_notes_ask_large_v2_again_without_repeating_qwen(self):
        self.seed({'qwen': '', 'error': FAILED})
        for u in self.units:
            saved = self.route.cached(self.make(), u, [])
            self.assertEqual(saved['witness'], {'qwen': ''})
            # a missing large-v2 answer is never silence: the clip stays unresolved until it is read
            entry = {'item': u, 'saved': saved}
            self.assertEqual(self.route.settle(entry)['status'], 'unresolved')
        model = Witness()
        entries, models = self.run_route(model)
        self.assertEqual([language for _, language in model.calls], [None, None])
        self.assertEqual(models.qwen_calls, 0)
        for entry in entries:
            self.assertEqual(entry['saved']['witness']['v2'], 'Hello there.')
            self.assertIsNone(self.make().get(entry['item'], 'evidence')['witness'].get('error'))

    def test_a_partly_written_old_large_v2_answer_is_asked_again(self):
        self.seed({'qwen': '', 'v2': 'Hel', 'v2_no_speech_prob': .2, 'error': FAILED})
        model = Witness()
        self.run_route(model)
        self.assertEqual(len(model.calls), 2)

    def test_a_complete_answer_starts_no_model(self):
        self.seed({'qwen': '', **FULL_V2})
        entries, models = self.run_route(None)          # loading large-v2 would return None and fail
        self.assertEqual((models.qwen_calls, [e['saved']['witness'] for e in entries]),
                         (0, [{'qwen': '', **FULL_V2}] * 2))

    def test_a_new_failure_is_noted_again_and_never_counts_as_an_answer(self):
        self.seed({'qwen': '', 'error': FAILED})
        entries, _ = self.run_route(Witness(fail=True))
        for entry in entries:
            self.assertIn('error', entry['saved']['witness'])
            self.assertEqual(self.route.settle(entry)['status'], 'unresolved')
            self.assertNotIn('v2', self.make().get(entry['item'], 'evidence')['witness'])


if __name__ == '__main__':
    unittest.main()
