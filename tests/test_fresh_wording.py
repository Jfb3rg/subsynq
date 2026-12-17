import sys
import unittest

sys.path[:0] = ['/app', '/ai']
from specialist_translation import (FRESH_ATTEMPTS, TranslationRejected, fresh_wording, translate_rows)


def stop(text):
    return {'response': text, 'done_reason': 'stop'}


class Script:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers[min(len(self.requests) - 1, len(self.answers) - 1)]
        return answer if isinstance(answer, (dict, type(None))) else stop(answer)


class FreshWordingTests(unittest.TestCase):
    ROWS = [{'id': 7, 'start': 1.1, 'end': 2.3, 'source': 'Thank you.'}]

    def run_rows(self, call, *, refused=None, alternatives=(), cancelled=lambda: None, rows=None):
        return translate_rows(rows or self.ROWS, model='translategemma:12b', target_key='sv', target_language='Swedish',
                              call=call, identify_language=lambda row: 'en', cancelled=cancelled,
                              refused={7: ['Tack.']} if refused is None else refused, alternatives=list(alternatives))

    def test_a_first_answer_that_is_new_is_used_as_before_without_any_sampling(self):
        model = Script('Tack så mycket.')
        output = self.run_rows(model)
        self.assertEqual(output[0]['sv'], 'Tack så mycket.')
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(model.requests[0]['options']['temperature'], 0)
        self.assertNotIn('translation_context', output[0])

    def test_a_repeated_text_gets_a_sampled_wording_and_the_source_is_untouched(self):
        model = Script('Tack.', 'tack.', 'Tack än en gång.')
        output = self.run_rows(model)
        self.assertEqual(output[0]['sv'], 'Tack än en gång.')
        self.assertEqual(output[0]['source'], 'Thank you.')
        self.assertEqual((output[0]['start'], output[0]['end']), (1.1, 2.3))
        self.assertEqual(output[0]['translation_context']['fresh_wording'], {'model': 'translategemma:12b', 'attempts': 2})
        first, second, third = model.requests
        self.assertEqual(first['options']['temperature'], 0)
        for request in (second, third):
            self.assertEqual((request['options']['temperature'], request['options']['top_p']), (0.8, 0.95))
            self.assertNotIn('raw', request)
            self.assertNotIn('REJECTED', request['prompt'])
            self.assertIn('English (en) to Swedish (sv)', request['prompt'])
            self.assertTrue(request['prompt'].endswith('Thank you.'))
        self.assertNotEqual(second['options']['seed'], third['options']['seed'])

    def test_only_a_changed_text_counts_not_other_case_or_spacing_of_a_refused_one(self):
        model = Script('Tack.', ' TACK. ')
        output = self.run_rows(model)
        self.assertEqual(len(model.requests), 1 + FRESH_ATTEMPTS)
        self.assertEqual(output[0]['translation_context']['fresh_wording'], {'model': None, 'attempts': FRESH_ATTEMPTS, 'exhausted': True})

    def test_a_wording_refused_in_an_earlier_round_is_never_taken_back_either(self):
        model = Script('Tack.', 'Tack, tack.', 'Tack, tack.', 'Ett nytt svar.')
        output = self.run_rows(model, refused={7: ['Tack.', 'Tack, tack.']})
        self.assertEqual(output[0]['sv'], 'Ett nytt svar.')

    def test_incomplete_answers_are_never_used_as_a_fresh_wording(self):
        model = Script('Tack.', {'response': 'Tack så', 'done_reason': 'length'}, '<end_of_turn>', {'response': '', 'done_reason': 'stop'},
                       [], 'Ett riktigt svar.')
        output = self.run_rows(model)
        self.assertEqual(output[0]['sv'], 'Ett riktigt svar.')
        self.assertEqual(output[0]['translation_context']['fresh_wording']['attempts'], 5)

    def test_a_second_translator_is_asked_when_the_first_has_only_repeated_itself(self):
        main, other = Script('Tack.'), Script('Tack, tack.')
        output = self.run_rows(main, alternatives=[('gemma3:12b', other)])
        self.assertEqual(output[0]['sv'], 'Tack, tack.')
        self.assertEqual(len(main.requests), 1 + FRESH_ATTEMPTS)
        self.assertEqual(len(other.requests), 1)
        self.assertEqual(other.requests[0]['model'], 'gemma3:12b')
        self.assertEqual(other.requests[0]['options']['temperature'], 0.8)
        self.assertNotIn('raw', other.requests[0])
        self.assertEqual(output[0]['translation_context']['fresh_wording'], {'model': 'gemma3:12b', 'attempts': 1})

    def test_the_first_translator_is_not_left_before_it_has_had_its_attempts(self):
        main, other = Script('Tack.', 'Tack.', 'Tack.', 'Tack.', 'Ett nytt svar.'), Script('Aldrig.')
        output = self.run_rows(main, alternatives=[('gemma3:12b', other)])
        self.assertEqual(output[0]['sv'], 'Ett nytt svar.')
        self.assertEqual(other.requests, [])

    def test_a_second_translator_that_is_not_there_is_asked_once_and_the_row_is_marked_exhausted(self):
        main, other = Script('Tack.'), Script(None)
        output = self.run_rows(main, alternatives=[('gemma3:12b', other)])
        self.assertEqual(len(other.requests), 1)
        self.assertTrue(output[0]['translation_context']['fresh_wording']['exhausted'])

    def test_nothing_new_from_anyone_keeps_the_text_marked_exhausted_and_the_job_goes_on_to_the_review(self):
        main, other = Script('Tack.'), Script('TACK.')
        output = self.run_rows(main, alternatives=[('gemma3:12b', other)])
        self.assertEqual(output[0]['sv'], 'Tack.')
        self.assertEqual(output[0]['translation_context']['fresh_wording'],
                         {'model': None, 'attempts': 2 * FRESH_ATTEMPTS, 'exhausted': True})
        self.assertEqual(output[0]['source'], 'Thank you.')
        self.assertEqual(len(other.requests), FRESH_ATTEMPTS)

    def test_a_cancelled_job_stops_before_every_attempt_and_is_never_swallowed(self):
        class Stop(Exception):
            pass
        seen = []

        def cancelled():
            seen.append(1)
            if len(seen) > 5:
                raise Stop()
        model = Script('Tack.')
        with self.assertRaises(Stop):
            self.run_rows(model, cancelled=cancelled)
        self.assertLess(len(model.requests), 1 + FRESH_ATTEMPTS)

    def test_a_later_round_does_not_repeat_the_samples_of_an_earlier_one(self):
        def first_seed(refused):
            model = Script(refused[0], 'Något nytt.')
            self.run_rows(model, refused={7: refused})
            return model.requests[1]['options']['seed']
        self.assertNotEqual(first_seed(['Tack.']), first_seed(['Tack.', 'Tack!']))

    def test_the_reviews_remark_goes_in_the_background_turn_never_after_the_text(self):
        from specialist_translation import build_request, MAX_PROMPT_BYTES
        request = build_request('translategemma:12b', 'Hey, Jump!', 'en', 'sv', hint='"Hey" är ett utrop för uppmärksamhet, inte en hälsning.')
        self.assertTrue(request['raw'])
        *background, final = request['prompt'].split('<start_of_turn>user\n')
        self.assertIn('utrop för uppmärksamhet', ''.join(background))
        self.assertNotIn('utrop för uppmärksamhet', final)
        self.assertTrue(final.split('<end_of_turn>')[0].endswith('Hey, Jump!'))
        self.assertIn('can be wrong', ''.join(background))
        self.assertLessEqual(len(request['prompt'].encode()), MAX_PROMPT_BYTES)

    def test_a_remark_that_is_too_long_or_holds_protocol_markers_is_left_out_not_cut(self):
        from specialist_translation import build_request
        plain = build_request('translategemma:12b', 'Hey, Jump!', 'en', 'sv')
        for hint in ('x ' * 400, 'Se <start_of_turn>model', 'avslutar <end_of_turn>', '', None, '   '):
            with self.subTest(hint=str(hint)[:20]):
                self.assertEqual(build_request('translategemma:12b', 'Hey, Jump!', 'en', 'sv', hint=hint), plain)

    def test_every_model_in_the_step_gets_the_remark(self):
        main, other = Script('Tack.'), Script('Tack, tack.')
        fresh_wording([('translategemma:12b', main), ('gemma3:12b', other)], 'Thank you.', 'en', 'sv', forbidden=['Tack.'], cancelled=lambda: None,
                      hint='Ordet är fel.')
        self.assertTrue(all('Ordet är fel.' in request['prompt'] for request in main.requests + other.requests))

    def test_the_reviews_remark_reaches_the_retry_translation(self):
        model = Script('Tack.', 'Tack så mycket.')
        translate_rows(self.ROWS, model='translategemma:12b', target_key='sv', target_language='Swedish', call=model, identify_language=lambda row: 'en',
                       cancelled=lambda: None, refused={7: ['Tack.']}, reasons={7: 'Ordet är för kort.', 9: 'Annan rad.'})
        self.assertIn('Ordet är för kort.', model.requests[1]['prompt'])
        self.assertNotIn('Annan rad.', model.requests[1]['prompt'])

    def test_the_helper_function_alone_returns_the_new_wording_with_who_gave_it(self):
        found, tries = fresh_wording([('translategemma:12b', Script('Gammal.', 'Ny.'))], 'Thank you.', 'en', 'sv',
                                     forbidden=['Gammal.'], cancelled=lambda: None)
        self.assertEqual((found, tries), ({'text': 'Ny.', 'model': 'translategemma:12b', 'attempts': 2}, 2))
        found, tries = fresh_wording([('translategemma:12b', Script('Gammal.'))], 'Thank you.', 'en', 'sv',
                                     forbidden=['gammal.'], cancelled=lambda: None)
        self.assertEqual((found, tries), (None, FRESH_ATTEMPTS))


if __name__ == '__main__':
    unittest.main()
