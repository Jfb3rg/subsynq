import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker
from translation_retry_evidence import rejected_reasons


def verdict(reason, category='grammar'):
    return {'flags': [{'id': 1, 'category': category, 'reason': reason, 'source_quote': 'I like you', 'target_quote': 'Jag gillar'}]}


SAMPLE = [{'id': 1, 'source': 'I like you, Gunn.', 'sv': 'Jag gillar dig, Gunn.'}]


class FlagValidationTests(unittest.TestCase):
    def test_a_placeholder_or_blank_padded_reason_is_not_a_verdict(self):
        for reason in ('none', 'none' + '\n' * 400, 'None.', 'N/A', 'ingen', '   ', 'fel', 'Ingen anmärkning', 'no defect found', 'grammar'):
            with self.subTest(reason=reason[:12]), self.assertRaises(ValueError):
                worker.validate_translation_flags(verdict(reason), SAMPLE, 'sv')

    def test_a_concrete_reason_still_passes_even_when_it_is_short(self):
        for reason in ('Fel kongruens: "en" borde vara "ett".', 'Ordet "gillar" saknar objekt.', 'Oöversatt ord.'):
            with self.subTest(reason=reason):
                self.assertEqual(len(worker.validate_translation_flags(verdict(reason), SAMPLE, 'sv')), 1)

    def test_a_reason_padded_with_blank_lines_is_read_with_the_whitespace_collapsed(self):
        padded = 'Fel kongruens i raden.' + '\n' * 300
        self.assertEqual(len(worker.validate_translation_flags(verdict(padded), SAMPLE, 'sv')), 1)


class ReasonsFromReportTests(unittest.TestCase):
    REPORT = {'rows': [], 'reviews': [{'ids': [1, 2], 'bad_ids': [1], 'flags': [
        {'id': 1, 'category': 'meaning', 'reason': 'Källans "Six" är siffran, inte kön.', 'source_quote': 'Six', 'target_quote': 'Sex'},
        {'id': 2, 'category': 'grammar', 'reason': 'none', 'source_quote': 'a', 'target_quote': 'b'}]}]}

    def test_the_first_real_reason_per_row_is_kept_and_placeholders_are_not(self):
        report = json.loads(json.dumps(self.REPORT))
        report['reviews'][0]['flags'].append({'id': 1, 'category': 'meaning', 'reason': 'En andra anmärkning om samma rad.', 'source_quote': 'a', 'target_quote': 'b'})
        self.assertEqual(rejected_reasons(report), {1: 'Källans "Six" är siffran, inte kön.'})

    def test_the_worker_reads_them_from_the_saved_report_and_survives_a_missing_one(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(worker, 'QUALITY_REPORTS', Path(folder)):
            self.assertEqual(worker.refused_reasons({'id': 49}), {})
            (Path(folder) / 'job-49.json').write_text(json.dumps(self.REPORT), encoding='utf-8')
            self.assertEqual(worker.refused_reasons({'id': 49}), {1: 'Källans "Six" är siffran, inte kön.'})
            (Path(folder) / 'job-49.json').write_text('{broken', encoding='utf-8')
            self.assertEqual(worker.refused_reasons({'id': 49}), {})


class WorkerRetryTests(unittest.TestCase):
    def test_a_row_the_translator_cannot_reword_goes_on_to_the_review_and_is_listed_and_logged(self):
        rows = [{'id': 9, 'start': 0.0, 'end': 1.0, 'source': 'Six underground.'}]
        requests = []

        def call(request):
            requests.append(request)
            return ({'done_reason': 'stop', 'response': '{"language":"en"}'} if 'format' in request else {'done_reason': 'stop', 'response': 'Sex under jord.'})
        job = {'id': -49}
        with patch.object(worker, 'MODEL_NAME', 'gemma4:12b'), patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', 'gemma4:12b'), patch.object(worker, 'ALTERNATIVE_MODEL_NAME', ''), \
                patch.object(worker, 'call_ollama', side_effect=call), patch.object(worker, 'check_cancelled'), patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'refused_reasons', return_value={9: 'Six är siffran.'}), patch('builtins.print') as printed:
            result = worker.translate_specialist(job, rows, refused={9: ['Sex under jord.']})
        self.assertEqual(result[0]['sv'], 'Sex under jord.')
        self.assertEqual(job['fresh_wording_exhausted'], [9])
        self.assertTrue(any('rad 9' in str(call.args[0]) and 'ingen ny formulering' in str(call.args[0]).lower() for call in printed.call_args_list))
        self.assertTrue(any('Six är siffran.' in request.get('prompt', '') for request in requests))


if __name__ == '__main__':
    unittest.main()
