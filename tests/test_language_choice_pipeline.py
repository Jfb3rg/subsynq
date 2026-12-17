import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path[:0] = ['/app', '/ai']
import language_packs
import language_regions
from language_readers import GENERALIST, READERS, SPANISH_MEXICAN, timed_rows

STATUS = {'models': [
    {'id': 'parakeet-english-v2', 'name': 'nvidia/parakeet-tdt-0.6b-v2', 'optional': True, 'language': 'en', 'state': 'present', 'enabled': True},
    {'id': 'whisper-french', 'name': 'bofenghuang/whisper-large-v3-french', 'optional': True, 'language': 'fr', 'state': 'present', 'enabled': False},
    {'id': 'whisper-spanish', 'name': 'HiTZ/whisper-large-v3-es', 'optional': True, 'language': 'es', 'state': 'present', 'enabled': False},
    {'id': 'ctc-spanish-mx', 'name': SPANISH_MEXICAN['name'], 'optional': True, 'language': 'es', 'state': 'present', 'enabled': False},
    {'id': 'whisper-nb-norwegian', 'name': 'NbAiLab/nb-whisper-large', 'optional': True, 'language': 'no', 'state': 'pending', 'enabled': True}]}


def unit(start, end, language):
    return {'start': start, 'end': end, 'language': language, 'status': 'candidate', 'basis': 'independent_language_agreement'}


def ready(reader):
    return language_packs.reader_ready(reader, STATUS, 'cpu')


class ReaderReadyTests(unittest.TestCase):
    def test_the_question_is_asked_of_the_readers_own_model(self):
        self.assertTrue(ready(READERS['en']))
        self.assertFalse(ready(READERS['fr']))
        self.assertFalse(ready(READERS['no']))
        self.assertFalse(ready(READERS['nn']))
        self.assertFalse(ready(SPANISH_MEXICAN))

    def test_a_reader_with_no_pack_and_the_generalist_are_not_a_pack_question(self):
        self.assertIsNone(ready(READERS['de']))
        self.assertIsNone(ready(GENERALIST))

    def test_on_a_rented_server_only_the_switch_counts(self):
        self.assertTrue(language_packs.reader_ready(READERS['no'], STATUS, 'cloud-vast'))
        self.assertFalse(language_packs.reader_ready(READERS['fr'], STATUS, 'cloud-vast'))


class RegionTests(unittest.TestCase):
    UNITS = [unit(0., 10., 'en'), unit(12., 20., 'fr'), unit(22., 30., 'fr'), unit(40., 50., 'en')]

    def test_a_language_whose_pack_is_off_is_read_by_the_generalist_and_marked(self):
        result = language_regions.regions(self.UNITS, 60., pack_ready=ready)
        french = [r for r in result if r['language'] == 'fr']
        self.assertEqual(len(french), 1)
        self.assertEqual((french[0]['reader']['id'], french[0]['missing_pack'], french[0]['generalist']), (GENERALIST['id'], 'fr', True))
        self.assertEqual((french[0]['start'], french[0]['end']), (12.0, 30.0))
        self.assertEqual(french[0]['allowed_languages'], ['fr'])
        self.assertFalse(french[0]['align_language'])
        english = [r for r in result if r['language'] == 'en']
        self.assertTrue(english and all(r['reader']['id'] == READERS['en']['id'] for r in english))

    def test_confirmed_language_without_a_specialist_uses_the_fallback_in_mixed_media(self):
        decisions = [unit(0., 4., 'en'), unit(5., 8., 'pt'), unit(9., 12., 'en')]
        result = language_regions.regions(decisions, 14., pack_ready=ready)
        english, portuguese, later_english = result
        self.assertEqual(english['reader'], READERS['en'])
        self.assertEqual(later_english['reader'], READERS['en'])
        self.assertEqual(portuguese['reader'], GENERALIST)
        self.assertEqual(portuguese['missing_specialist'], 'pt')
        self.assertEqual(portuguese['allowed_languages'], ['pt'])
        self.assertEqual((portuguese['owner_start'], portuguese['owner_end']), (5., 8.))
        rows = timed_rows({'text': 'Olá.', 'items': [{'text': 'Olá.', 'start': .2, 'end': .7, 'language': 'pt'}],
                           'generalist_language_items': True}, portuguese)
        self.assertEqual(rows[0]['language_specialist_missing'], 'pt')

    def test_italian_stays_on_whisper_v3_with_the_specialist_paused_even_when_pack_is_on(self):
        reader = READERS['it']
        entry = {'id': reader['id'], 'name': reader['name'], 'optional': True, 'language': 'it',
                 'state': 'present', 'enabled': True, 'paused': True}
        for device in ('cpu', 'cloud-vast'):
            with self.subTest(device=device):
                pick = lambda reader: language_packs.reader_ready(reader, {'models': [entry]}, device)
                result, = language_regions.regions([unit(2., 8., 'it')], 10., pack_ready=pick)
                self.assertEqual(result['reader'], GENERALIST)
                self.assertEqual(result['missing_pack'], 'it')
                entry['paused'] = False
                active, = language_regions.regions([unit(2., 8., 'it')], 10., pack_ready=pick)
                self.assertEqual(active['reader'], reader)
                entry['paused'] = True

    def test_spanish_with_its_pack_off_gets_no_mexican_alternative(self):
        result = language_regions.regions([unit(0., 10., 'es')], 20., pack_ready=ready)
        self.assertEqual([r['reader']['id'] for r in result], [GENERALIST['id']])

    def test_with_every_language_off_the_job_still_has_regions(self):
        result = language_regions.regions([unit(0., 10., 'fr'), unit(20., 30., 'es')], 40., pack_ready=ready)
        self.assertEqual({r['missing_pack'] for r in result}, {'fr', 'es'})

    def test_without_the_question_or_with_no_pack_nothing_changes(self):
        plain = language_regions.regions(self.UNITS, 60.)
        self.assertEqual(language_regions.regions(self.UNITS, 60., pack_ready=lambda reader: None), plain)
        self.assertTrue(all(r['reader']['id'] != GENERALIST['id'] for r in plain))

    def test_a_long_run_is_split_like_a_specialists(self):
        units = [unit(float(start), float(start + 10), 'fr') for start in range(0, 200, 12)]
        result = language_regions.regions(units, 220., pack_ready=ready)
        self.assertGreater(len(result), 1)
        self.assertTrue(all(r['end'] - r['start'] <= 90.0001 for r in result))


class TimedRowTests(unittest.TestCase):
    def test_rows_read_for_a_missing_pack_say_so(self):
        region = {'start': 12., 'end': 30., 'owner_start': 12., 'owner_end': 30., 'language': 'fr', 'reader': dict(GENERALIST), 'generalist': True,
                  'missing_pack': 'fr', 'allow_empty_specialist': True}
        reading = {'text': 'Bonjour.', 'items': [{'text': 'Bonjour.', 'start': 1.0, 'end': 1.6, 'language': 'fr'}], 'generalist_language_items': True}
        rows = timed_rows(reading, region)
        self.assertEqual((rows[0]['source_reader'], rows[0]['language_pack_missing']), (GENERALIST['id'], 'fr'))

    def test_other_rows_do_not_carry_the_mark(self):
        region = {'start': 0., 'end': 5., 'owner_start': 0., 'owner_end': 5., 'language': 'en', 'reader': dict(READERS['en']), 'allow_empty_specialist': True}
        rows = timed_rows({'text': 'Hello.', 'items': [{'text': 'Hello.', 'start': .5, 'end': 1.}]}, region)
        self.assertNotIn('language_pack_missing', rows[0])


class WorkerTests(unittest.TestCase):
    def setUp(self):
        import worker
        self.worker = worker

    def test_a_specialist_whose_pack_is_off_is_never_loaded(self):
        worker = self.worker
        region = {'start': 0., 'end': 4., 'language': 'fr', 'reader': dict(READERS['fr'])}
        models = mock.Mock()
        with mock.patch.object(worker, 'STANDARD_PIPELINE', True), mock.patch.object(worker, 'require_standard_device'), \
                mock.patch.object(language_packs, 'load', return_value=STATUS), mock.patch.object(worker, 'require_active_model') as require, \
                mock.patch.object(worker.subprocess, 'run') as run:
            with self.assertRaises(language_packs.LanguagePackOff) as caught:
                worker.read_language_region({'id': 1}, Path('m.mkv'), models, 'cpu', region, Path('/tmp/x.wav'))
        self.assertIsInstance(caught.exception, ValueError)
        self.assertIn('franska', str(caught.exception))
        models.create_whisper.assert_not_called()
        require.assert_not_called()
        run.assert_not_called()

    def test_the_generalist_and_a_ready_pack_are_read_as_before(self):
        worker = self.worker
        with mock.patch.object(worker, 'STANDARD_PIPELINE', True), mock.patch.object(language_packs, 'load', return_value=STATUS):
            worker.check_language_pack({'language': 'en', 'reader': dict(READERS['en'])}, 'cpu')
            worker.check_language_pack({'language': 'fr', 'reader': dict(GENERALIST)}, 'cpu')
            worker.check_language_pack({'language': 'de', 'reader': dict(READERS['de'])}, 'cpu')

    def test_the_report_says_the_pack_is_off(self):
        worker = self.worker
        rows = [{'id': 3, 'start': 12.5, 'end': 13.1, 'source': 'Bonjour.', 'sv': 'Hej.', 'source_reader': GENERALIST['id'], 'language_pack_missing': 'fr'},
                {'id': 4, 'start': 40., 'end': 41., 'source': 'Oui.', 'sv': 'Ja.', 'source_reader': GENERALIST['id']}]
        listed = {row['id']: row['reason'] for row in worker.generalist_doubtful_rows({}, rows, set())}
        self.assertIn('franska', listed[3])
        self.assertIn('inte påslaget', listed[3])
        self.assertNotIn('inte påslaget', listed[4])

    def test_specialist_planning_uses_the_package_state_on_the_job_device(self):
        import region_routing

        decision = {'status': 'candidate', 'language': 'en', 'start': 0., 'end': 5.}
        with mock.patch.object(language_packs, 'load', return_value={'models': []}) as packs, \
                mock.patch.object(language_packs, 'reader_ready', return_value=False) as ready:
            plans = region_routing.specialist_regions(self.worker, 'cloud-vast', [decision], 5.)
        packs.assert_called_once()
        reader, _, device = ready.call_args.args
        self.assertEqual((reader['id'], device), ('parakeet-en-v2', 'cloud-vast'))
        self.assertTrue(plans[0]['missing_pack'])
        self.assertTrue(plans[0]['generalist'])


if __name__ == '__main__':
    unittest.main()
