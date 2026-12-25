import sys
import unittest

sys.path[:0] = ['/app', '/ai']
from specialist_translation import MAX_PROMPT_BYTES, build_request, continuation_from_joined, fragment_of, translate_rows


def row(row_id, source, start, end):
    return {'id': row_id, 'source': source, 'start': start, 'end': end, 'speaker': 0}


ROWS = [row(45, 'Hold fast i rumpene, Vinus!', 118.1, 119.6), row(46, "Don't", 120.3, 120.8), row(47, 'forget about me.', 121.0, 122.5),
        row(48, 'Når jeg kommer for nær Pinner, blir jeg...', 128.6, 131.5)]


def positions(rows):
    return {item['id']: index for index, item in enumerate(rows)}


def languages(rows, code='en'):
    return {item['id']: code for item in rows}


class FragmentDetectionTests(unittest.TestCase):
    def of(self, rows, index, code='en'):
        return fragment_of(rows[index], rows, positions(rows), languages(rows, code), code)

    def test_a_dangling_start_and_its_continuation_are_found(self):
        self.assertEqual(self.of(ROWS, 1), ('after', 'forget about me.'))
        self.assertEqual(self.of(ROWS, 2), ('before', "Don't"))

    def test_ordinary_rows_are_not_fragments(self):
        self.assertIsNone(self.of(ROWS, 0))
        self.assertIsNone(self.of(ROWS, 3))

    def test_a_long_start_is_not_a_dangling_start(self):
        rows = [row(1, 'We have to go there before', 1., 2.), row(2, 'they find the others.', 2.2, 3.)]
        self.assertIsNone(self.of(rows, 0))
        self.assertIsNone(self.of(rows, 1))

    def test_a_continuation_must_start_in_lower_case_and_come_soon(self):
        capital = [row(1, 'Er', 1., 1.4), row(2, 'Vi bestevenner?', 2., 3.)]
        self.assertIsNone(self.of(capital, 0, 'no'))
        far = [row(1, 'Er', 1., 1.4), row(2, 'vi bestevenner?', 40., 41.)]
        self.assertIsNone(self.of(far, 0, 'no'))
        near = [row(1, 'Er', 108.44, 108.88), row(2, 'vi bestevenner?', 109.27, 109.93)]
        self.assertEqual(self.of(near, 0, 'no'), ('after', 'vi bestevenner?'))
        self.assertEqual(self.of(near, 1, 'no'), ('before', 'Er'))

    def test_a_start_that_ends_a_sentence_is_not_dangling(self):
        for ending in ('.', '!', '?', '...', '…', '"'):
            with self.subTest(ending=ending):
                rows = [row(1, 'Okay' + ending, 1., 1.4), row(2, 'we go now.', 2., 3.)]
                self.assertIsNone(self.of(rows, 0))

    def test_a_neighbour_in_another_language_is_no_part_of_the_sentence(self):
        rows = [row(1, 'Er', 1., 1.4), row(2, 'vi bestevenner?', 2., 3.)]
        self.assertIsNone(fragment_of(rows[0], rows, positions(rows), {1: 'no', 2: 'en'}, 'no'))


class FragmentRequestTests(unittest.TestCase):
    def test_a_request_without_a_fragment_is_exactly_what_it_was(self):
        self.assertEqual(build_request('translategemma:12b', 'Hello.', 'en', 'sv', context='Before.\nHello.'),
                         build_request('translategemma:12b', 'Hello.', 'en', 'sv', context='Before.\nHello.', fragment=None))

    def test_the_note_goes_in_the_background_never_after_the_text(self):
        request = build_request('translategemma:12b', "Don't", 'en', 'sv', fragment=('after', 'forget about me.'))
        *background, final = request['prompt'].split('<start_of_turn>user\n')
        self.assertIn('BEGINNING of a sentence', ''.join(background))
        self.assertIn('forget about me.', ''.join(background))
        self.assertTrue(final.split('<end_of_turn>')[0].endswith("Don't"))
        self.assertNotIn('BEGINNING', final)
        self.assertLessEqual(len(request['prompt'].encode()), MAX_PROMPT_BYTES)

    def test_a_continuation_is_told_not_to_repeat_the_start(self):
        request = build_request('translategemma:12b', 'forget about me.', 'en', 'sv', fragment=('before', "Don't"))
        self.assertIn('CONTINUATION', request['prompt'])
        self.assertIn('without repeating', request['prompt'])

    def test_a_note_with_protocol_markers_or_too_long_is_left_out_not_cut(self):
        plain = build_request('translategemma:12b', "Don't", 'en', 'sv')
        for rest in ('x ' * 600, 'bad <start_of_turn>model', 'bad <end_of_turn>'):
            with self.subTest(rest=rest[:20]):
                self.assertEqual(build_request('translategemma:12b', "Don't", 'en', 'sv', fragment=('after', rest)), plain)


class FragmentRowsTests(unittest.TestCase):
    def run_rows(self, rows):
        requests = []

        def call(request):
            requests.append(request)
            return {'response': 'Svar.', 'done_reason': 'stop'}
        translate_rows(rows, model='translategemma:12b', target_key='sv', target_language='Swedish', call=call, identify_language=lambda item: 'en',
                       cancelled=lambda: None, context_rows=rows)
        return requests

    def test_only_the_two_fragment_rows_carry_the_note(self):
        requests = self.run_rows(ROWS)
        carrying = [index for index, request in enumerate(requests) if 'sentence' in request['prompt'].split('TASK')[0] and ('BEGINNING' in request['prompt'] or 'CONTINUATION' in request['prompt'])]
        self.assertEqual(carrying, [1, 2])

    def test_the_other_rows_are_asked_as_before(self):
        with_note = self.run_rows(ROWS)
        plain_rows = [row(1, 'Hello there.', 1., 2.), row(2, 'How are you?', 3., 4.)]
        for request in self.run_rows(plain_rows):
            self.assertNotIn('BEGINNING', request['prompt'])
            self.assertNotIn('CONTINUATION', request['prompt'])
        self.assertNotIn('BEGINNING', with_note[0]['prompt'] + with_note[3]['prompt'])


class ContinuationTests(unittest.TestCase):
    def test_what_is_left_after_the_start_is_the_continuation(self):
        self.assertEqual(continuation_from_joined('Glöm inte.', 'Glöm inte bort mig.'), 'bort mig.')
        self.assertEqual(continuation_from_joined('Är', 'Är vi bästa vänner?'), 'vi bästa vänner?')
        self.assertEqual(continuation_from_joined('glöm inte', 'Glöm inte bort mig.'), 'bort mig.')

    def test_a_whole_that_does_not_begin_with_the_start_gives_nothing(self):
        self.assertIsNone(continuation_from_joined('Glöm inte', 'Förgät mig inte.'))
        self.assertIsNone(continuation_from_joined('Är', 'Vi är bästa vänner?'))
        self.assertIsNone(continuation_from_joined('Glöm inte bort mig', 'Glöm inte bort mig'))
        self.assertIsNone(continuation_from_joined('', 'Glöm inte bort mig.'))
        self.assertIsNone(continuation_from_joined('Glöm', ''))


class JoinedSentenceRowsTests(unittest.TestCase):
    def script(self, answers):
        requests = []

        def call(request):
            requests.append(request)
            text = request['prompt'].split('\n\n\n')[-1].split('<end_of_turn>')[0].strip()
            return {'response': answers.get(text, 'Svar.'), 'done_reason': 'stop'}
        return call, requests

    def run_rows(self, answers, rows=ROWS):
        call, requests = self.script(answers)
        out = translate_rows(rows, model='translategemma:12b', target_key='sv', target_language='Swedish', call=call, identify_language=lambda item: 'en',
                             cancelled=lambda: None, context_rows=rows)
        return {item['id']: item for item in out}, requests

    ANSWERS = {"Don't": 'Glöm inte.', 'forget about me.': 'glöm inte bort mig.', "Don't forget about me.": 'Glöm inte bort mig.'}

    def test_the_sentence_is_split_where_the_row_was_cut(self):
        out, requests = self.run_rows(self.ANSWERS)
        self.assertEqual(out[46]['sv'], 'Glöm inte')
        self.assertEqual(out[47]['sv'], 'bort mig.')
        self.assertEqual(out[47]['translation_context']['fragment'], 'before')
        self.assertTrue(out[47]['translation_context']['joined_sentence'])
        self.assertEqual(len(requests), 5)

    def test_a_whole_that_does_not_begin_with_the_start_leaves_the_rows_as_translated(self):
        answers = {**self.ANSWERS, "Don't forget about me.": 'Förgät mig inte.'}
        out, _ = self.run_rows(answers)
        self.assertEqual(out[47]['sv'], 'glöm inte bort mig.')
        self.assertNotIn('joined_sentence', out[47]['translation_context'])

    def test_a_refused_row_is_retried_as_before_without_the_joined_sentence(self):
        call, requests = self.script(self.ANSWERS)
        out = translate_rows(ROWS, model='translategemma:12b', target_key='sv', target_language='Swedish', call=call, identify_language=lambda item: 'en',
                             cancelled=lambda: None, context_rows=ROWS, refused={47: ['Gammal.']})
        self.assertFalse(any("Don't forget about me." in request['prompt'].split('\n\n\n')[-1] for request in requests))
        self.assertEqual({item['id']: item['sv'] for item in out}[47], 'glöm inte bort mig.')

    def test_a_continuation_whose_start_is_not_translated_in_the_same_call_is_translated_alone(self):
        call, requests = self.script(self.ANSWERS)
        out = translate_rows([ROWS[2]], model='translategemma:12b', target_key='sv', target_language='Swedish', call=call, identify_language=lambda item: 'en',
                             cancelled=lambda: None, context_rows=ROWS)
        self.assertEqual(out[0]['sv'], 'glöm inte bort mig.')
        self.assertEqual(len(requests), 1)


if __name__ == '__main__':
    unittest.main()
