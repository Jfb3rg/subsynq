from pipeline_profiles import separate_translator
import copy
import hashlib
import io
import json
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker
from specialist_translation import TranslationRejected, build_request, translate_rows, MAX_PROMPT_BYTES


class SpecialistTranslationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {'id': 7, 'start': 1.1, 'end': 2.3, 'source': 'Thank you.', 'source_unclear': True},
            {'id': 9, 'start': 2.4, 'end': 4.0, 'source': 'Tack så mycket.'},
        ]

    def translate(self, call, **kwargs):
        return translate_rows(self.rows, model='translategemma:12b', target_key='sv',
                              target_language='Swedish', call=call,
                              identify_language=lambda row: 'en' if row['id'] == 7 else 'sv',
                              cancelled=lambda: None, **kwargs)

    def test_adjacent_question_disambiguates_a_place_spelling_used_as_a_name(self):
        context = [
            {'id': 11, 'start': 33.22, 'end': 36.94, 'source': "T'es la plus grande journaliste de"},
            {'id': 12, 'start': 36.94, 'end': 37.24, 'source': 'France.'},
            {'id': 13, 'start': 37.92, 'end': 38.32, 'source': 'France.'},
            {'id': 14, 'start': 39.24, 'end': 41.96, 'source': 'Pourquoi ce besoin de vous mettre en scène?'},
        ]
        from translation_qa import file_consistency_flags, swedish_context_flags

        calls = []

        def model(request):
            calls.append(request)
            return {'response': 'Frankrike.', 'done_reason': 'stop'}

        def translate(rows):
            return translate_rows([rows[1], rows[2]], model='gemma4:12b', target_key='sv',
                                  target_language='Swedish', call=model, identify_language=lambda row: 'fr',
                                  cancelled=lambda: None, context_rows=rows, context_languages={i: 'fr' for i in range(11,15)})

        output = translate(context)
        self.assertEqual(len(calls), 1)
        self.assertEqual([(r['source'], r['sv'], r['start'], r['end']) for r in output],
                         [('France.', 'Frankrike.', 36.94, 37.24), ('France.', 'France.', 37.92, 38.32)])
        self.assertEqual(swedish_context_flags([context[0], *output, context[3]]), [])
        same_person = {'id': 42, 'source': 'Elle pleure, la France, maintenant...', 'sv': 'France gråter nu...'}
        self.assertNotIn(12, {f['id'] for f in file_consistency_flags([context[0], *output, context[3], same_person])})
        wrong_name = [{**output[1], 'sv': 'Frankrike.'}]
        self.assertEqual([flag['id'] for flag in swedish_context_flags([context[0], output[0], *wrong_name, context[3]])], [13])
        wrong_country = {**output[0], 'sv': 'France.'}
        self.assertEqual([flag['id'] for flag in swedish_context_flags([context[0], wrong_country, output[1], context[3]])], [12])
        for control in (
            {**context[3], 'source': 'Cet été, les prix ont augmenté.'},
            {**context[3], 'start': 40.2},
        ):
            with self.subTest(control=control):
                result = translate([*context[:3], control])
                self.assertEqual([row['sv'] for row in result], ['Frankrike.', 'Frankrike.'])

    def test_same_context_also_protects_an_english_form_of_address(self):
        from translation_qa import direct_address_place_name

        rows = [
            {'source': "You're the best reporter in India.", 'end': 6.5},
            {'source': 'India,', 'start': 6.8, 'end': 7.0},
            {'source': 'How did you get that interview?', 'start': 7.2},
        ]
        self.assertEqual(direct_address_place_name(rows, 1), 'India')
        rows[0]['source'] = "You're quick. We filmed in India."
        self.assertIsNone(direct_address_place_name(rows, 1))

    def test_french_person_reference_preserves_the_name_after_translation(self):
        from translation_qa import deterministic_flags

        context = [
            {'id': 12, 'start': 36, 'end': 37, 'source': "T'es la plus grande journaliste de France.", 'sv': 'Du är Frankrikes främsta journalist.'},
            {'id': 13, 'start': 37.5, 'end': 38, 'source': 'France.', 'sv': 'France.'},
            {'id': 14, 'start': 39, 'end': 42, 'source': 'Pourquoi ce besoin de vous mettre en scène?', 'sv': 'Varför vill du stå i centrum?'},
            {'id': 42, 'start': 96.184, 'end': 97.524, 'source': 'Elle pleure, la France, maintenant...'},
            {'id': 43, 'start': 98.804, 'end': 100.024, 'source': "Cette célébrité s'y démonte...", 'sv': 'Den här kändisen faller sönder...'},
        ]

        def translate(rows):
            return translate_rows([rows[3]], model='gemma4:12b', target_key='sv', target_language='Swedish',
                                  identify_language=lambda row: 'fr', cancelled=lambda: None,
                                  context_rows=rows, context_languages={r['id']: 'fr' for r in rows},
                                  call=lambda _: {'response': 'Frankrike gråter nu...', 'done_reason': 'stop'})[0]

        repaired = translate(context)
        self.assertEqual(repaired['sv'], 'France gråter nu...')
        self.assertEqual({key: repaired[key] for key in context[3]}, context[3])
        correct = [*context[:3], repaired, context[4]]
        wrong = [*context[:3], {**repaired, 'sv': 'Frankrike gråter nu...'}, context[4]]
        self.assertNotIn(42, {f['id'] for f in deterministic_flags(correct)})
        self.assertIn(42, {f['id'] for f in deterministic_flags(wrong)})
        country = {**context[4], 'source': 'Cette nation traverse une crise.'}
        self.assertEqual(translate([*context[:4], country])['sv'], 'Frankrike gråter nu...')
        without_address = {**context[1], 'source': 'Monsieur.'}
        self.assertEqual(translate([context[0], without_address, *context[2:]])['sv'], 'Frankrike gråter nu...')

    def test_swedish_grammar_repairs_are_applied_in_the_normal_translation_path(self):
        from translation_qa import swedish_grammar_flags

        rows = [
            {'id': 3, 'start': 10.84, 'end': 14.36, 'source': 'Je ne crois pas avoir'},
            {'id': 4, 'start': 14.36, 'end': 15., 'source': 'été sourd.'},
            {'id': 21, 'start': 49.98, 'end': 51.18, 'source': "Talent qu’elle a, cette fille."},
            {'id': 38, 'start': 87.86, 'end': 88.96, 'source': 'Tout ce théâtre est con.'},
        ]
        drafts = ['Jag tror inte att jag har varit', 'var döv.', 'Vilket talang den här tjejen har.',
                  'Hela det här teaterleken är helt jävla idiotiskt.']
        replies = iter(drafts)
        translated = translate_rows(rows, model='gemma4:12b', target_key='sv', target_language='Swedish',
                                    identify_language=lambda row: 'fr', cancelled=lambda: None, context_rows=rows,
                                    call=lambda _: {'response': next(replies), 'done_reason': 'stop'})
        self.assertEqual([r['sv'] for r in translated], [
            drafts[0], 'döv.', 'Vilken talang den här tjejen har.', 'Hela den här teaterleken är helt jävla idiotisk.',
        ])
        self.assertEqual([{key:r[key] for key in old} for old, r in zip(rows, translated)], rows)
        self.assertEqual({f['id'] for f in swedish_grammar_flags([{**r,'sv':d} for r,d in zip(rows,drafts)])}, {4,21,38})
        self.assertEqual(swedish_grammar_flags(translated), [])

    def test_swedish_grammar_controls_preserve_valid_adverbs_and_independent_verbs(self):
        from translation_qa import repair_swedish_agreement, repair_swedish_auxiliary_continuation

        self.assertEqual(repair_swedish_agreement('Den här filmen är idiotiskt bra.'), 'Den här filmen är idiotiskt bra.')
        before = {'source': 'On a pu avoir', 'end': 14.36}
        now = {'source': 'été difficile.', 'start': 14.36}
        self.assertEqual(repair_swedish_auxiliary_continuation({**before,'source':'Je ne crois pas.'}, now,
                                                            'Jag har varit', 'Var han där?'), 'Var han där?')
        self.assertEqual(repair_swedish_auxiliary_continuation(before, {**now,'start':15.4},
                                                            'Jag har varit', 'var svårt.'), 'var svårt.')

    def test_double_passive_preserves_tense_and_negation_in_swedish(self):
        from translation_qa import repair_swedish_passive, swedish_grammar_flags

        self.assertEqual(repair_swedish_passive('Han blev inte grips.'), 'Han blev inte gripen.')
        for text in ('Hon blir räddad.', 'Hon räddas.', 'Hon blir rädd.', 'De blir intervjuade.',
                     'Hon blev intervjuad och han greps.'):
            self.assertEqual(repair_swedish_passive(text), text)
        bad = {**self.rows[0], 'sv': 'Hon blir arresteras.'}
        result = self.translate(lambda _: {'response': bad['sv'], 'done_reason': 'stop'})
        self.assertEqual(result[0]['sv'], 'Hon blir arresterad.')
        self.assertEqual([flag['id'] for flag in swedish_grammar_flags([bad])], [bad['id']])

    def test_swedish_time_range_can_recover_the_opening_preposition(self):
        from translation_qa import repair_open_swedish_time_range

        source = 'Den dagen jeg mista henne til i dag...'
        draft = 'Den dagen jag förlorade henne till idag...'
        self.assertEqual(repair_open_swedish_time_range(source, draft), 'Från den dagen jag förlorade henne till idag...')
        for control in ('Den dagen jag förlorade henne.', 'Från den dagen jag förlorade henne till i dag.',
                        'Den dagen jag har sett fram till idag.'):
            self.assertEqual(repair_open_swedish_time_range(source, control), control)

    def test_self_presentation_is_translated_without_inventing_a_stage(self):
        from translation_qa import repair_french_stage_calque, swedish_context_flags

        row = {'id': 14, 'start': 39.24, 'end': 41.96, 'source': 'Pourquoi ce besoin de vous mettre en scène?'}
        draft = 'Varför det där behovet av att sätta upp en scen för dig?'
        output, = translate_rows([row], model='gemma4:12b', target_key='sv', target_language='Swedish',
                                 identify_language=lambda _: 'fr', cancelled=lambda: None,
                                 call=lambda _: {'response': draft, 'done_reason': 'stop'})
        self.assertEqual(output['sv'], 'Varför det där behovet av att iscensätta dig själv?')
        self.assertTrue(output['translation_context']['reflexive_meaning_repaired'])
        self.assertEqual({key: output[key] for key in row}, row)
        self.assertEqual(len(swedish_context_flags([{**row, 'sv': draft}])), 1)
        self.assertEqual(swedish_context_flags([output]), [])
        self.assertEqual(repair_french_stage_calque('Faut-il monter une scène pour toi?', draft), draft)
        self.assertEqual(repair_french_stage_calque('Pourquoi avons-nous besoin de vous mettre en scène?', draft), draft)
        self.assertEqual(repair_french_stage_calque(row['source'], 'Varför vill du stå i centrum?'), 'Varför vill du stå i centrum?')
        self.assertEqual(repair_french_stage_calque(row['source'], 'Varför detta behov av att sätta upp en scen för er?'),
                         'Varför detta behov av att iscensätta sig?')

    def test_each_language_routes_independently_and_source_fields_are_untouched(self):
        original = copy.deepcopy(self.rows)
        calls = []
        def model(request):
            calls.append(request)
            return {'response': 'Tack.', 'done_reason': 'stop'}
        output = self.translate(model)
        self.assertEqual(self.rows, original)
        self.assertEqual(output, [{**original[0], 'sv': 'Tack.', 'translation_source_language': 'en'},
                                  {**original[1], 'sv': original[1]['source'], 'translation_source_language': 'sv'}])
        self.assertEqual(len(calls), 1)
        self.assertNotIn('system', calls[0])
        self.assertNotIn('format', calls[0])
        self.assertNotIn('source_unclear', calls[0]['prompt'])
        self.assertIn('English (en) to Swedish (sv)', calls[0]['prompt'])

    def test_incomplete_empty_and_non_object_responses_are_rejected(self):
        for response in [None, [], {'response': 'Tack.', 'done_reason': 'length'},
                         {'response': '', 'done_reason': 'stop'},
                         {'response': '<end_of_turn>', 'done_reason': 'stop'}]:
            with self.subTest(response=response), self.assertRaises(TranslationRejected):
                self.translate(lambda request: response)

    def test_rejected_wording_is_not_silently_reintroduced(self):
        output = self.translate(lambda request: {'response': 'Tack.', 'done_reason': 'stop'}, refused={7: ['TACK.']})
        self.assertTrue(output[0]['translation_context']['fresh_wording']['exhausted'])

    def test_language_unknown_and_long_sources_stop_without_truncation(self):
        for language, source in [('unknown', 'Hello.'), ('en', 'x' * 801), ('ta', 'அ' * 300)]:
            with self.subTest(language=language), self.assertRaises(TranslationRejected):
                build_request('translategemma:12b', source, language, 'sv')

    def test_every_installed_specialist_language_can_reach_translation(self):
        from language_readers import READERS
        for language in READERS:
            with self.subTest(language=language):
                request=build_request('translategemma:12b','A short cue.',language,'sv')
                self.assertIn('to Swedish (sv)',request['prompt'])
        request=build_request('translategemma:12b','唔該你幫我開門。','yue','sv')
        self.assertIn('Cantonese (yue)',request['prompt'])
        rows=[{'id':1,'start':1.,'end':2.,'source':'唔該你幫我開門。','source_language':'yue'}]
        out=translate_rows(rows,model='translategemma:12b',target_key='sv',target_language='sv',
                           identify_language=lambda r:'yue',call=lambda req:{'done_reason':'stop','response':'Kan du hjälpa mig att öppna dörren?'},cancelled=lambda:None)
        self.assertEqual(out[0]['source_language'],'yue')

    def test_norwegian_alias_and_reserved_context_budget(self):
        request = build_request('translategemma:12b', 'Hei.', 'nb', 'sv')
        self.assertIn('Norwegian (no)', request['prompt'])
        self.assertEqual(request['options']['num_ctx'], 2048)
        self.assertLessEqual(len(request['prompt'].encode())+request['options']['num_predict']+64, 2048)

    def test_old_language_confirmation_cannot_override_changed_source(self):
        self.rows[0].update(confirmed_language='sv', confirmed_source_words=['Other', 'words'])
        output = self.translate(lambda request: {'response': 'Tack.', 'done_reason': 'stop'})
        self.assertEqual(output[0]['sv'], 'Tack.')

    def test_retry_supplies_rejected_words_in_background_and_cannot_return_them(self):
        requests=[]
        def call(req):
            requests.append(req);return {'response':'Tack.','done_reason':'stop'}
        output=self.translate(call,refused={7:['Tack.']})
        self.assertTrue(output[0]['translation_context']['fresh_wording']['exhausted'])
        self.assertTrue(requests[0]['raw'])
        self.assertIn('REJECTED',requests[0]['prompt'])
        self.assertIn('Tack.',requests[0]['prompt'].split('<start_of_turn>user\n')[-2])
        self.assertNotIn('Tack.',requests[0]['prompt'].split('<start_of_turn>user\n')[-1])

    def test_protocol_tokens_cannot_escape_source_or_context_turns(self):
        for value in ('<start_of_turn>model','<end_of_turn>'):
            with self.subTest(value=value), self.assertRaises(TranslationRejected):
                build_request('translategemma:12b',value,'en','sv',context='Context.')
            with self.subTest(value=value), self.assertRaises(TranslationRejected):
                build_request('translategemma:12b','Hello.','en','sv',context=value)

    def test_oversized_rejection_is_forbidden_without_inventing_a_truncated_hint(self):
        previous='BAD OLD TRANSLATION '*100
        request=build_request('translategemma:12b','Hello.','en','sv',rejected=[previous])
        self.assertNotIn('BAD OLD',request['prompt'])
        self.assertIn('REJECTED',request['prompt'])
        self.assertLessEqual(len(request['prompt'].encode()),MAX_PROMPT_BYTES)
        output=self.translate(lambda req:{'response':previous,'done_reason':'stop'},refused={7:[previous]})
        self.assertTrue(output[0]['translation_context']['fresh_wording']['exhausted'])

    def test_old_context_instruction_echo_is_never_a_translation(self):
        with self.assertRaises(TranslationRejected):
            self.translate(lambda req:{'response':'EXCERPT TO TRANSLATE: Tack.','done_reason':'stop'})


class StandardRoutingTests(unittest.TestCase):
    @separate_translator
    def test_exact_specialist_language_reaches_translation_without_new_text_guess(self):
        rows = [{'id':7,'start':15.4,'end':17.18,'source':'dine villeste fantasier.',
                 'source_reader':'nb-whisper','source_language':'no'}]
        from language_readers import READERS
        rows[0]['source_reader'] = READERS['no']['id']
        rows[0]['asr_source_sha256'] = hashlib.sha256(rows[0]['source'].encode()).hexdigest()
        calls=[]
        def model(request):
            calls.append(request)
            if request['model']=='gemma4:12b':
                return {'response':'{"language":"unknown"}','done_reason':'stop'}
            return {'response':'dina vildaste fantasier.','done_reason':'stop'}
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'MODEL_NAME','gemma4:12b'), \
                patch.object(worker,'call_ollama',side_effect=model),patch.object(worker,'check_cancelled'):
            output=worker.translate_specialist({'id':-78},rows)
            self.assertEqual(output[0]['source'],rows[0]['source'])
            self.assertEqual(output[0]['sv'],'dina vildaste fantasier.')
            self.assertEqual([r['model'] for r in calls],['translategemma:12b'])
            self.assertIn('Norwegian (no)',calls[0]['prompt'])
            for changed in ({'source':'Changed text.'},{'source_reader':'whisper-large-v3'},
                            {'source_language':'en'},{'asr_source_sha256':'stale'}):
                calls.clear()
                with self.subTest(changed=changed),self.assertRaises(TranslationRejected):
                    worker.translate_specialist({'id':-78},[{**rows[0],**changed}])
                self.assertEqual([r['model'] for r in calls],['gemma4:12b'])

    def test_translation_only_cpu_and_cloud_gpu_do_not_probe_or_select_local_gpu(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'LANGUAGE_READERS', False), patch.object(worker, 'gpu_health') as probe:
            for preference in ('nvidia', 'cloud-cpu-vast'):
                with self.subTest(preference=preference), self.assertRaises(RuntimeError):
                    worker.select_job_hardware({'id': 90000}, preference)
            self.assertEqual(worker.select_job_hardware({'id': 90000}, 'cpu'), (None, False))
            self.assertEqual(worker.select_job_hardware({'id': 90000}, 'cloud-vast'), (None, False))
        probe.assert_not_called()

    @separate_translator
    def test_translation_uses_specialist_and_judgment_uses_gemma4_on_same_cloud(self):
        rows = [{'id': 3, 'start': 0.1, 'end': 1.2, 'source': 'Thank you.'},
                {'id': 4, 'start': 1.3, 'end': 2.0, 'source': 'Tack.'}]
        calls = []
        def model(request):
            calls.append(request)
            if request['model'] == 'gemma4:12b':
                source = json.loads(request['prompt'])['source']
                return {'done_reason': 'stop', 'response': json.dumps({'language': 'en' if source == 'Thank you.' else 'sv'})}
            self.assertEqual(request['model'], 'translategemma:12b')
            return {'response': 'Tack.', 'done_reason': 'stop'}
        with patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'MODEL_NAME', 'gemma4:12b'), \
                patch.object(worker, 'call_ollama', side_effect=model), \
                patch.object(worker, 'check_cancelled'):
            job = {'id': 90000}
            result = worker.translate(job, rows)
        self.assertEqual([r['model'] for r in calls], ['gemma4:12b', 'gemma4:12b', 'translategemma:12b'])
        self.assertEqual([{k: r[k] for k in rows[0]} for r in result], rows)

        self.assertEqual(result[1]['sv'], 'Tack.')
        self.assertEqual(result[1]['translation_origins']['sv']['language_basis'], 'judgment')
        self.assertEqual(job['spoken_swedish_ids'], [])

    @separate_translator
    def test_cloud_plan_and_reporting_do_not_alias_gemma4_as_translategemma(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'MODEL_NAME', 'gemma4:12b'), \
                patch.object(worker, 'REVIEW_MODEL_NAME', 'gemma4:12b'), \
                patch.object(worker, 'CLOUD_REVIEW_MODEL', 'auto'), \
                patch.object(worker.MODEL_JOB, 'cloud_models', ['translategemma:12b', 'gemma4:26b'], create=True):
            models, aliases, minimum = worker.cloud_model_plan('cuda', 24)
            self.assertEqual(models, ['translategemma:12b', 'gemma4:26b'])
            self.assertEqual(aliases, {'gemma4:12b': 'gemma4:26b'})
            self.assertEqual(minimum, 22)
            self.assertEqual(worker.shown_model_name('gemma4:12b'), 'gemma4:26b')
            self.assertEqual(worker.shown_model_name('translategemma:12b'), 'translategemma:12b')
            with self.assertRaises(RuntimeError):
                worker.cloud_model_plan('cpu', 24)

    def test_standard_rejects_unselected_device_and_missing_cloud_before_network(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker.urllib.request, 'urlopen') as network:
            for device in ('cloud-cpu-vast', '', None):
                with self.subTest(device=device), patch.object(worker.MODEL_JOB, 'device', device, create=True):
                    with self.assertRaises(RuntimeError):
                        worker.call_ollama({'model': 'translategemma:12b', 'prompt': 'Hello.'})
            with patch.object(worker.MODEL_JOB, 'device', 'cloud-vast', create=True), \
                    patch.object(worker, 'cloud_base_url', return_value=None):
                with self.assertRaises(RuntimeError):
                    worker.call_ollama({'model': 'translategemma:12b', 'prompt': 'Hello.'})
        network.assert_not_called()

    def test_cpu_translation_uses_local_endpoint_and_forces_cpu_options(self):
        response = io.BytesIO(json.dumps({'model': 'translategemma:12b', 'done': True, 'response': 'Tack.', 'done_reason': 'stop'}).encode())
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'require_active_model'), \
                patch.object(worker.MODEL_JOB, 'device', 'cpu', create=True), \
                patch.object(worker.MODEL_JOB, 'job_id', None, create=True), \
                patch.object(worker, 'TRANSLATE_URL', 'http://translate-engine:11434/api/generate'), \
                patch.object(worker, 'log_model_timing'), \
                patch.object(worker.urllib.request, 'urlopen', return_value=response) as network:
            result = worker.call_ollama({'model': 'translategemma:12b', 'prompt': 'Hello.',
                                         'options': {'num_gpu': 999, 'temperature': 0}})
        request = network.call_args.args[0]
        self.assertEqual(request.full_url, 'http://translate-engine:11434/api/generate')
        self.assertEqual(json.loads(request.data)['options'],
                         {'num_gpu': 0, 'use_mmap': True, 'temperature': 0})
        self.assertEqual(result['response'], 'Tack.')

    def test_cpu_job_cannot_accidentally_generate_on_leftover_cloud_endpoint(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'require_active_model'), \
                patch.object(worker.MODEL_JOB, 'device', 'cpu', create=True), \
                patch.object(worker, 'TRANSLATE_URL', 'https://rental.invalid/ollama/api/generate'), \
                patch.object(worker.urllib.request, 'urlopen') as network:
            with self.assertRaisesRegex(RuntimeError, 'CPU-jobbet har en molnanslutning'):
                worker.call_ollama({'model': 'translategemma:12b', 'prompt': 'Hello.'})
        network.assert_not_called()


class ContextTranslationTests(unittest.TestCase):
    def rows(self, texts):
        return [{'id': i, 'start': float(i), 'end': float(i)+.8, 'source': text,
                 'source_unclear': True, 'sv': 'OLD TARGET MUST NOT BE CONTEXT'} for i, text in enumerate(texts)]

    def run_translation(self, rows, *, pending=None, context=None, languages=None):
        requests = []
        def call(request):
            requests.append(request)
            return {'done_reason': 'stop', 'response': 'En översättning.'}
        output = translate_rows(rows if pending is None else pending, model='translategemma:12b',
                                target_key='sv', target_language='sv', identify_language=lambda r: 'en',
                                call=call, cancelled=lambda: None, context_rows=rows if context is None else context,
                                context_languages=languages or {})
        return output, requests

    def test_complete_original_context_and_only_requested_excerpt_without_changing_source_fields(self):
        rows = self.rows(['The guests arrived early.', 'We had enough chairs.', 'Everyone sat down.'])
        original = copy.deepcopy(rows)
        output, requests = self.run_translation(rows)
        passage = '\n'.join(r['source'] for r in rows)
        for row, translated, request in zip(rows, output, requests):
            self.assertIn('CONTEXT:\n'+passage+'\nTranslate line ', request['prompt'])
            self.assertIn(f"ID={row['id']} ",request['prompt'])
            self.assertTrue(request['raw'])
            self.assertEqual(request['prompt'].split('<start_of_turn>user\n')[-1], build_request('translategemma:12b',row['source'],'en','sv')['prompt']+'<end_of_turn>\n<start_of_turn>model\n')
            self.assertIn(row['source']+'<end_of_turn>',request['prompt'])
            self.assertNotIn('OLD TARGET', request['prompt'])
            self.assertEqual(translated['translation_context']['mode'], 'full')
            self.assertEqual(translated['translation_context']['ids'], [0, 1, 2])
            self.assertEqual({k: translated[k] for k in row if k != 'sv'}, {k: v for k, v in row.items() if k != 'sv'})
        self.assertEqual(rows, original)

    def test_bounded_window_keeps_whole_neighbors_and_reports_partial_coverage(self):
        rows = self.rows(['First short sentence.', 'A long neighboring source sentence. '*80,
                          'We waited.', 'Nobody left.', 'Another long neighboring source sentence. '*80,
                          'Last short sentence.'])
        output, requests = self.run_translation(rows, pending=[rows[2]], languages={r['id']: 'en' for r in rows})
        self.assertEqual(output[0]['translation_context']['ids'], [2, 3])
        self.assertEqual(output[0]['translation_context']['mode'], 'window')
        self.assertNotIn('First short', requests[0]['prompt'])
        self.assertNotIn('Last short', requests[0]['prompt'])
        self.assertIn('CONTEXT:\nWe waited.\nNobody left.', requests[0]['prompt'])
        self.assertLessEqual(len(requests[0]['prompt'].encode()), MAX_PROMPT_BYTES)
        self.assertEqual(requests[0]['options']['num_ctx'], 2048)

    def test_unknown_or_other_language_boundary_is_not_crossed(self):
        rows = self.rows(['A distant English line.', 'Bonjour.', 'The current English line.', 'Another English line.'])
        for boundary in ('fr', 'unknown'):
            output, _ = self.run_translation(rows, pending=[rows[2]], languages={0:'en', 1:boundary, 2:'en', 3:'en'})
            self.assertEqual(output[0]['translation_context']['ids'], [2, 3])

    def test_stale_context_or_duplicate_ids_stop_before_translation(self):
        rows = self.rows(['Source A.', 'Source B.'])
        for context in ([{**rows[0], 'source': 'Changed source.'}, rows[1]], [rows[0], rows[0]]):
            with self.assertRaises(TranslationRejected):
                self.run_translation(rows, pending=[rows[0]], context=context, languages={0:'en', 1:'en'})

    def test_too_long_full_context_is_rejected_without_truncating_text(self):
        with self.assertRaises(TranslationRejected):
            build_request('translategemma:12b', 'Short.', 'en', 'sv', context='X'*MAX_PROMPT_BYTES)

    def test_rejected_cue_retries_without_neighbor_speech_and_keeps_provenance(self):
        rows=self.rows(['Hello.', 'She went home.'])
        calls=[]
        out=translate_rows([rows[0]],model='translategemma:12b',target_key='sv',target_language='sv',
                           identify_language=lambda r:'en',call=lambda req:(calls.append(req) or {'done_reason':'stop','response':'Hallå.'}),
                           cancelled=lambda:None,context_rows=rows,context_languages={0:'en',1:'en'},refused={0:['Hej. Hon gick hem.']})
        self.assertEqual(out[0]['translation_context']['mode'],'isolated_retry')
        self.assertEqual(out[0]['translation_context']['ids'],[0])
        self.assertNotIn('She went home.',calls[0]['prompt'])
        self.assertEqual(out[0]['source'],rows[0]['source'])
        self.assertEqual(out[0]['start'],rows[0]['start'])

    @separate_translator
    def test_retry_context_cache_is_tied_to_exact_source_and_not_used_to_skip_language_judgment(self):
        rows = self.rows(['She opened the window.', 'The room was warm.'])
        job, requests = {'id': -77}, []
        def model(request):
            requests.append(request)
            if request['model']=='gemma4:12b':
                return {'done_reason':'stop', 'response':'{"language":"en"}'}
            return {'done_reason':'stop', 'response':'En översättning.'}
        with patch.object(worker,'MODEL_NAME','gemma4:12b'), patch.object(worker,'call_ollama',side_effect=model), \
                patch.object(worker,'check_cancelled'):
            worker.translate_specialist(job, rows)
            result = worker.translate_specialist(job, [rows[0]], context_rows=rows)
            self.assertEqual(result[0]['translation_context']['ids'], [0,1])
            changed = [rows[0], {**rows[1], 'source':'A new source in another language.'}]
            result = worker.translate_specialist(job, [rows[0]], context_rows=changed)
        self.assertEqual(result[0]['translation_context']['mode'], 'single_row')
        self.assertNotIn('another language', requests[-1]['prompt'])
        self.assertEqual(sum(r['model']=='gemma4:12b' for r in requests),4)


if __name__ == '__main__':
    unittest.main()
