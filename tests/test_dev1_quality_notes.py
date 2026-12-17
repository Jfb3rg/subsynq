import unittest
from unittest.mock import Mock

from dev1_quality_notes import check_rows


class QualityNotesTests(unittest.TestCase):
    def test_retry_after_repair_preserves_times_and_dialogue(self):
        worker = Mock()
        worker.translate.return_value = [{'sv': 'Kom hit. (Oklar källtext.)'}]
        rows = [{'id': 8, 'start': 1, 'end': 2, 'source': 'Come here.', 'sv': 'Kom hit. (Otydligt källmaterial.)'}]
        report = {}
        check_rows(worker, {}, rows, report)
        self.assertEqual(rows[0]['sv'], 'Kom hit.')
        self.assertEqual(rows[0]['end'], 2)
        self.assertEqual(report['quality_notes'][0]['after'], 'Kom hit.')

    def test_spoken_dialogue_and_stage_directions(self):
        worker = Mock()
        rows = [{'id': 9, 'source': 'The source is unclear.', 'sv': 'Källmaterialet är otydligt.'},
                {'id': 10, 'source': 'Look! (laughs)', 'sv': 'Titta! (skrattar)'}]
        check_rows(worker, {}, rows, {})
        worker.translate.assert_not_called()
