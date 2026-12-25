import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import language_unit_cache as cache_module
from language_unit_cache import LanguageUnitCache

CONDITIONS = {'models': {'qwen': 'Qwen/Qwen3-ASR-1.7B'}, 'track': '0:a:0', 'whisper_revision': 'a' * 40,
              'readers': 'r1', 'decoding': 'd1'}


def line(start, end, context=(0., 6.)):
    return {'start': start, 'end': end, 'context_start': context[0], 'context_end': context[1]}


def evidence(language, words):
    return {'readings': {language: {'specialist': words, 'qwen': words, 'v2': words}}, 'witness': None}


# The reviewed counterexample: two lines share one context, French then German; also in the middle of longer audio.
SHORT = (line(2.0, 2.8), line(3.5, 4.0))
LONG = (line(29.0, 30.15, (25., 35.)), line(30.15, 31.0, (25., 35.)))
ANSWERS = (evidence('fr', 'Nous partons maintenant.'), evidence('de', 'Wir gehen jetzt.'))


class CacheV2Tests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def make(self, directory=None, **conditions):
        return LanguageUnitCache(self.folder.name if directory is None else directory, 'abc123', 'cpu',
                                 conditions={**CONDITIONS, **conditions})

    def fill(self, items, order=(0, 1), save=True):
        cache = self.make()
        for i in order:
            cache.put(items[i], 'evidence', ANSWERS[i])
        if save:
            cache.save()
        return cache

    def languages(self, cache, items):
        found = []
        for item in items:
            saved = cache.get(item, 'evidence')
            found.append(sorted(saved['readings']) if saved else None)
        return found

    def test_french_and_german_stay_two_areas_with_off_empty_warm_and_reverse_order(self):
        for items in (SHORT, LONG):
            with self.subTest(at=items[0]['start']):
                off = LanguageUnitCache(None, 'abc123', 'cpu', conditions=CONDITIONS)
                off.put(items[0], 'evidence', ANSWERS[0])
                self.assertEqual(self.languages(off, items), [None, None])            # off: nothing reused
                self.assertEqual(self.languages(self.make(), items), [None, None])    # empty
                self.fill(items)
                self.assertEqual(self.languages(self.make(), items), [['fr'], ['de']])  # warm, after restart
                for p in Path(self.folder.name).glob('*.json'):
                    p.unlink()
                self.fill(items, order=(1, 0))
                self.assertEqual(self.languages(self.make(), items), [['fr'], ['de']])  # reverse order

    def test_a_shared_context_still_shares_its_language_verdict(self):
        cache = self.make()
        cache.put(SHORT[0], 'qwen', {'language': 'fr'})
        cache.save()
        self.assertEqual(self.make().get(SHORT[1], 'qwen')['language'], 'fr')   # same context, same conditions

    def test_one_sample_another_revision_or_another_track_is_a_new_reading(self):
        self.fill(SHORT)
        moved = dict(SHORT[0], end=SHORT[0]['end'] + 1/16000)
        self.assertIsNone(self.make().get(moved, 'evidence'))
        self.assertIsNone(self.make(whisper_revision='b' * 40).get(SHORT[0], 'evidence'))
        self.assertIsNone(self.make(track='0:a:1').get(SHORT[0], 'evidence'))
        self.assertIsNone(self.make(readers='r2').get(SHORT[0], 'evidence'))
        self.assertIsNone(LanguageUnitCache(self.folder.name, 'abc123', 'cuda', conditions=CONDITIONS).get(SHORT[0], 'evidence'))
        self.assertIsNotNone(self.make().get(SHORT[0], 'evidence'))
        # half a sample is the same exact sample index: sample bounds, not floating seconds, are the key
        self.assertIsNotNone(self.make().get(dict(SHORT[0], end=SHORT[0]['end'] + .4/16000), 'evidence'))

    def test_old_german_words_never_win_when_only_french_is_allowed(self):
        cache = self.make()
        cache.put(SHORT[0], 'evidence', {'readings': {**ANSWERS[1]['readings'], **ANSWERS[0]['readings']}, 'witness': None})
        cache.save()
        saved = self.make().get(SHORT[0], 'evidence', allowed=['fr'])
        self.assertEqual(sorted(saved['readings']), ['fr'])
        self.assertEqual(self.make().get(SHORT[0], 'evidence', allowed=[])['readings'], {})

    def test_interrupted_work_is_not_saved_and_a_failed_write_keeps_the_previous_file(self):
        self.fill(SHORT, order=(0,))
        before = (Path(self.folder.name) / 'abc123.v2.json').read_bytes()
        unsaved = self.make()
        unsaved.put(SHORT[1], 'evidence', ANSWERS[1])          # stopped before save()
        self.assertEqual(self.languages(self.make(), SHORT), [['fr'], None])
        with patch.object(cache_module.os, 'replace', side_effect=OSError('stopped')):
            unsaved.save()
        self.assertEqual((Path(self.folder.name) / 'abc123.v2.json').read_bytes(), before)
        self.assertEqual([p.name for p in Path(self.folder.name).iterdir()], ['abc123.v2.json'])   # no partial file left

    def test_old_v1_entries_and_incomplete_answers_are_misses(self):
        legacy = Path(self.folder.name) / 'abc123.json'
        legacy.write_text(json.dumps({'version': cache_module.LEGACY_VERSION, 'devices': {'cpu': {
            '0.0000-6.0000': {'qwen': {'language': 'de'}, 'evidence': ANSWERS[1]}}}}))
        cache = self.make()
        self.assertIsNone(cache.get(SHORT[0], 'qwen'))
        self.assertIsNone(cache.get(SHORT[0], 'evidence'))
        cache.put(SHORT[0], 'evidence', {'readings': {'fr': 'not a reading'}, 'witness': None})
        cache.put(SHORT[1], 'evidence', {'readings': {'de': {'specialist': 'Wir', 'error': 'HTTP 500'}}, 'witness': None})
        cache.save()
        again = self.make()
        self.assertIsNone(again.get(SHORT[0], 'evidence'))
        self.assertEqual(again.get(SHORT[1], 'evidence')['readings'], {'de': {'specialist': 'Wir'}})  # the failed step runs again
        self.assertIn('HTTP 500', (Path(self.folder.name) / 'abc123.v2.json').read_text())          # kept as checkpoint note only
        self.assertEqual(json.loads(legacy.read_text())['version'], cache_module.LEGACY_VERSION)       # v1 file untouched

    def test_a_rejected_model_answer_is_never_written(self):
        cache = self.make()
        cache.put(SHORT[0], 'qwen', {'language': 'fr', 'validation': {'status': 'rejected', 'reasons': ['device_mismatch']}})
        cache.put(SHORT[0], 'whisper', {'language': 'fr', 'probability': .9, 'validation': {'status': 'unknown_identity'}})
        cache.save()
        self.assertIsNone(self.make().get(SHORT[0], 'qwen'))
        self.assertIsNone(self.make().get(SHORT[0], 'whisper'))

    def test_the_evidence_route_filters_saved_readings_by_todays_candidates(self):
        try:
            import reader_language_evidence as route
        except Exception as error:
            self.skipTest(f'evidence route not importable here: {error}')
        cache = self.make()
        cache.put(SHORT[0], 'evidence', {'readings': {**ANSWERS[1]['readings'], **ANSWERS[0]['readings']}, 'witness': None})
        self.assertEqual(sorted(route.cached(cache, SHORT[0], ['fr'])['readings']), ['fr'])
        self.assertEqual(sorted(route.cached(cache, SHORT[0])['readings']), ['de', 'fr'])   # old call stays compatible

    def test_unknown_model_identity_neither_reads_nor_writes(self):
        self.fill(SHORT)
        unknown = self.make(whisper_revision=None)
        self.assertEqual(unknown.unknown_identity, ['whisper_revision'])
        self.assertIsNone(unknown.get(SHORT[0], 'evidence'))
        unknown.put(SHORT[1], 'qwen', {'language': 'de'})
        unknown.save()
        self.assertIsNone(self.make().get(SHORT[1], 'qwen'))                     # nothing leaked into the known partition
        self.assertIsNone(self.make(readers=None).get(SHORT[0], 'evidence'))

    def test_a_failed_verdict_request_is_never_an_empty_verdict(self):
        cache = self.make()
        cache.put(SHORT[0], 'qwen', {'language': None, 'error': 'HTTP 500'})
        cache.put(SHORT[0], 'third', {'language': None, 'probability': .1, 'error': 'timeout'})
        cache.save()
        self.assertIsNone(self.make().get(SHORT[0], 'qwen'))
        self.assertIsNone(self.make().get(SHORT[0], 'third'))
        cache = self.make()
        cache.put(SHORT[0], 'qwen', {'language': None})                          # a valid empty answer stays reusable
        self.assertEqual(cache.get(SHORT[0], 'qwen'), {'language': None})

    def test_conflicts_missing_or_malformed_receipts_cannot_become_cached_agreement(self):
        for name in ('qwen', 'whisper', 'third'):
            for extra in ({}, {'validation': {'status': 'valid'}}, {'source_sha256': 'aa'},
                          *({'source_sha256': 'aa', 'validation': {'status': status}}
                            for status in ('broken', 'language_conflict', 'valid_empty', 'rejected'))):
                with self.subTest(model=name, extra=extra):
                    cache = self.make()
                    cache.put(SHORT[0], name, dict(language='en', probability=.97, **extra))
                    cache.save()
                    self.assertIsNone(self.make().get(SHORT[0], name, source_sha256='aa'))

    def test_a_verdict_bound_to_other_clip_bytes_is_a_miss(self):
        cache = self.make()
        cache.put(SHORT[0], 'qwen', {'language': 'fr', 'source_sha256': 'aa', 'validation': {'status': 'valid'}})
        cache.save()
        self.assertIsNone(self.make().get(SHORT[0], 'qwen', source_sha256='bb'))
        self.assertEqual(self.make().get(SHORT[0], 'qwen', source_sha256='aa')['language'], 'fr')
        self.assertEqual(self.make().get(SHORT[1], 'qwen')['language'], 'fr')    # no clip hash given: old call unchanged

    def test_interrupted_evidence_resumes_only_missing_steps_and_reverse_order_after_restart(self):
        # French read fully, German stopped after its specialist; restart in reverse order.
        cache = self.make()
        cache.put(SHORT[1], 'evidence', {'readings': {'de': {'specialist': 'Wir gehen jetzt.', 'error': 'JobCancelled'}}, 'witness': None})
        cache.put(SHORT[0], 'evidence', ANSWERS[0])
        cache.save()
        again = self.make()
        german, french = again.get(SHORT[1], 'evidence', allowed=['fr', 'de']), again.get(SHORT[0], 'evidence', allowed=['fr', 'de'])
        self.assertEqual(german['readings'], {'de': {'specialist': 'Wir gehen jetzt.'}})   # qwen/v2 missing: they run again
        self.assertEqual(french['readings'], ANSWERS[0]['readings'])
        self.assertEqual(again.get(SHORT[1], 'evidence', allowed=['fr'])['readings'], {})  # German never decides a French-only line


class RoutingConditionTests(unittest.TestCase):
    def test_remote_weights_never_inherit_local_revisions(self):
        from language_unit_cache import reader_revisions
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / 'huggingface/hub/models--Qwen--Qwen3-ASR-1.7B'
            (folder/'refs').mkdir(parents=True)
            self.assertIsNone(reader_revisions('cpu', False, root))
            for revision in ('a'*40, 'b'*40):
                (folder/'refs/main').write_text(revision)
                snapshot = folder/'snapshots'/revision
                snapshot.mkdir(parents=True)
                (snapshot/'config.json').write_text('{}')
                self.assertEqual(reader_revisions('cpu', False, root)['qwen'], revision)
                self.assertIsNone(reader_revisions('cloud-vast', False, root))
                self.assertIsNone(reader_revisions('cpu', True, root))

    def test_conditions_name_track_revision_readers_and_rule(self):
        try:
            import region_routing as routing
        except Exception as error:
            self.skipTest(f'routing not importable here: {error}')

        class Worker:
            @staticmethod
            def audio_map(job):
                return f"0:{job['audio_stream']}"
        with patch('language_unit_cache.primary_revision', return_value='c' * 40):
            first = routing.cache_conditions(Worker, {'audio_stream': 1}, 'cpu')
            second = routing.cache_conditions(Worker, {'audio_stream': 2}, 'cpu')
        self.assertEqual((first['track'], first['whisper_revision']), ('0:1', 'c' * 40))
        self.assertTrue(first['readers'] and first['evidence_rule'])
        self.assertEqual(first['evidence_models']['witness'], 'large-v2')
        with patch('language_unit_cache.primary_revision', return_value=None):
            self.assertIsNone(routing.cache_conditions(Worker, {'audio_stream': 1}, 'cpu')['whisper_revision'])
        self.assertNotEqual(cache_module.conditions_digest(first), cache_module.conditions_digest(second))


if __name__ == '__main__':
    unittest.main()
