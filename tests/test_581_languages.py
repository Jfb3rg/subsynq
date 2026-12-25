import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

sys.path[:0] = ['/app', '/ai']
import generalist_reader
import region_routing
import language_inventory
import language_map
import language_registry as registry
import language_regions as routing
import specialist_translation as st
import worker
from language_readers import GENERALIST, READERS

MAP_CODES = set('af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu hy id is it ja jw ka kk km kn '
                'ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl '
                'tr tt uk ur uz vi yi yo zh yue'.split())
ROUTED = set('en sv de fr es it pt nl da no nn fi pl cs ru uk tr ar hi ta ja ko zh yue'.split())
MODEL = 'translategemma:12b'


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def spoken(i, text='Det här är en replik.', language='sv', reader='kb-swedish', **extra):
    return {'id': i, 'start': float(i), 'end': i + .8, 'source': text, 'source_language': language, 'source_reader': reader,
            'asr_source_sha256': sha(text), **extra}


def translate(rows, languages, basis, *, target='sv', refused=None, alternatives=(), call=None):
    asked = []

    def answer(request):
        asked.append(request)
        return {'done_reason': 'stop', 'response': 'Översatt text.'}
    out = st.translate_rows(rows, model=MODEL, target_key=target, target_language=target, identify_language=lambda row: languages[row['id']],
                            call=call or answer, cancelled=lambda: None, refused=refused, alternatives=alternatives,
                            language_basis={row['id']: basis for row in rows})
    return out, asked


class Register(unittest.TestCase):
    def test_variant_evidence_reader_pack_and_fact_rules(self):
        import language_readers, language_packs, source_facts, meaning_guard
        for raw, code, rule in [('nb-NO','no','no'),('nob','no','no'),('nno','nn','no'),('nn','nn','no'),
                                ('es-MX','es','es'),('zh-yue','yue','yue'),('zh-Hans','zh','zh')]:
            with self.subTest(raw=raw):
                reader = READERS[code]
                self.assertEqual(language_readers.reader_for(raw),reader)
                region = dict(start=0,end=2,status='candidate',language=raw)
                planned, = language_readers.plan(dict(status='complete',duration_seconds=2,regions=[region]))
                self.assertEqual(planned['language'],code)
                self.assertEqual(planned.get('raw_language',code),raw)
                self.assertEqual(planned['reader'],reader)
                self.assertEqual(source_facts.language_code(raw),rule)
                self.assertEqual(meaning_guard._language_code(raw),rule)
                model=dict(id='test',name=reader['name'],optional=True,language=rule,enabled=True,paused=True,state='present')
                for device in ('cpu','cuda','cloud-vast'):
                    state = language_packs.state(raw,dict(models=[model]),device)
                    self.assertEqual(state,'paused')
                    missing = dict(models=[model],missing_languages=[rule])
                    self.assertEqual(language_packs.state(raw,missing,device),'unknown')
        self.assertIsNone(language_readers.reader_for('xx'))
        self.assertIsNone(language_readers.reader_for('de','nb-norwegian'))
        self.assertEqual(language_packs.pack_models('zh-yue',dict(models=[model])),[])


    def test_all_100_codes_have_one_complete_entry(self):
        self.assertEqual(len(MAP_CODES), 100)
        self.assertEqual(registry.CODES, MAP_CODES)
        self.assertEqual(language_map.LANGUAGE_CODES, MAP_CODES)
        for code in MAP_CODES:
            entry = registry.parse(code)
            self.assertEqual((entry['raw'], entry['code'], entry['known']), (code, code, True))
            self.assertTrue(entry['name'] and entry['family'] and entry['scripts'], code)
        self.assertEqual(len({entry['name'] for entry in registry.LANGUAGES.values()}), 100)

    def test_known_spellings_map_explicitly_and_keep_what_they_said(self):
        for raw, code in {'nb': 'no', 'nob': 'no', 'nn': 'nn', 'nno': 'nn', 'no': 'no', 'nb-NO': 'no', 'nn_NO': 'nn', 'es-MX': 'es', 'pt-BR': 'pt',
                          'zh-Hans': 'zh', 'zh-yue': 'yue', 'jv': 'jw', 'jw': 'jw', 'EN': 'en'}.items():
            with self.subTest(raw):
                self.assertEqual(registry.canonical(raw), code)
                self.assertEqual(registry.parse(raw)['raw'], raw)
        self.assertEqual(registry.parse('nb-NO')['variant'], 'nb')
        self.assertEqual(registry.parse('es-MX')['region'], 'MX')
        self.assertEqual(registry.parse('zh-Hans')['script'], 'Hans')
        self.assertEqual(registry.iso_code('jw'), 'jv')

    def test_unknown_codes_stay_unknown_and_only_norwegian_names_are_joined(self):
        for raw in (None, '', 'xx', 'zz-unknown', 'unknown', 'nospeech', 'ceb', 7, True, 'e', 'en-', 'en us'):
            with self.subTest(raw=raw):
                self.assertIsNone(registry.canonical(raw))
                self.assertFalse(registry.same_language(raw, raw))
                self.assertFalse(registry.same_language(raw, 'en'))
        joined = {(a, b) for a in MAP_CODES for b in MAP_CODES if a < b and registry.same_language(a, b)}
        self.assertEqual(joined, {('nn', 'no')})
        self.assertFalse(registry.same_language('zh', 'yue'))           # one reader package, two languages

    def test_a_check_without_rules_says_so(self):
        for language, status in (('nb', 'supported'), ('en-GB', 'supported'), ('el', 'insufficient_support'), ('xx', 'unknown_language'), (None, 'unknown_language')):
            self.assertEqual(registry.check_support('amount', language, ('en', 'no'))['status'], status)


class Pairs(unittest.TestCase):
    def test_exactly_the_earlier_codes_are_allowed_and_none_is_called_proven(self):
        for target in ('sv', 'en'):
            coverage = registry.translation_coverage(MODEL, target)
            self.assertEqual(set(coverage), MAP_CODES)
            self.assertEqual({code for code, pair in coverage.items() if pair['allowed']}, ROUTED)
            self.assertFalse(any(pair['proven'] for pair in coverage.values()))
            self.assertEqual({coverage[code]['status'] for code in MAP_CODES - ROUTED}, {'unknown'})
        self.assertEqual({code for code in MAP_CODES if st.language_code(code)}, ROUTED)

    def test_the_other_76_build_only_an_isolated_question(self):
        for code in sorted(MAP_CODES - ROUTED):
            with self.subTest(code):
                with self.assertRaises(st.UnsupportedTranslation):
                    st.build_request(MODEL, 'x', code, 'sv')
                prompt = st.build_request(MODEL, 'x', code, 'sv', isolated=True)['prompt']
                self.assertIn(f"{registry.LANGUAGES[code]['name']} ({registry.iso_code(code)}) to Swedish (sv)", prompt)
        with self.assertRaises(st.TranslationRejected):
            st.build_request(MODEL, 'x', 'xx', 'sv', isolated=True)

    def test_evidence_opens_one_model_one_pair_and_a_refusal_closes_it(self):
        entry = {(MODEL, 'el', 'sv'): {'revision': 'r1', 'evidence': 'synthetic'}}
        with patch.dict(registry.TRANSLATION_VERIFIED, entry):
            self.assertTrue(registry.translation_support(MODEL, 'el', 'sv')['proven'])
            self.assertFalse(registry.translation_support(MODEL, 'el', 'en')['allowed'])
            self.assertFalse(registry.translation_support('gemma4:12b', 'el', 'sv')['allowed'])
            out, asked = translate([spoken(1, 'Καλημέρα.', 'el', GENERALIST['id'])], {1: 'el'}, 'generalist')
            self.assertEqual((len(asked), out[0]['translation_origins']['sv']['translation_support']), (1, 'verified'))
            with patch.dict(registry.TRANSLATION_REFUSED, {(MODEL, 'el', 'sv'): 'failed_trial'}):
                self.assertEqual(registry.translation_support(MODEL, 'el', 'sv')['status'], 'unsupported')
        with patch.dict(registry.TRANSLATION_VERIFIED, {(MODEL, 'el', 'sv'): {'revision': 'r1'}}):
            self.assertFalse(registry.translation_support(MODEL, 'el', 'sv')['allowed'])       # no evidence, no pair

    def test_independent_rows_are_finished_and_blocked_rows_are_named(self):
        rows = [spoken(0, 'Hello.', 'en'), spoken(1, 'Καλημέρα.', 'el'), spoken(2, 'Bonjour.', 'fr'), spoken(3, '???', None)]
        with self.assertRaises(st.UnsupportedTranslation) as caught:
            translate(rows, {0: 'en', 1: 'el', 2: 'fr', 3: 'unknown'}, 'specialist')
        error = caught.exception
        self.assertEqual([row['id'] for row in error.completed], [0, 2])
        self.assertEqual([(b['id'], b['source'], b['reason']) for b in error.blocked],
                         [(1, 'el', 'no_evidence_for_pair'), (3, None, 'source_language_unknown')])
        self.assertEqual(error.blocked[1]['source_raw'], 'unknown')

    def test_only_a_permitted_alternative_is_used_and_an_absent_one_is_reported(self):
        rows = [spoken(1, 'Καλημέρα.', 'el')]
        helper = Mock(return_value={'done_reason': 'stop', 'response': 'God morgon.'})
        with self.assertRaises(st.UnsupportedTranslation):
            translate(rows, {1: 'el'}, 'specialist', alternatives=[('gemma4:12b', helper)])
        helper.assert_not_called()
        with patch.dict(registry.TRANSLATION_VERIFIED, {('gemma4:12b', 'el', 'sv'): {'revision': 'r', 'evidence': 'synthetic'}}):
            out, asked = translate(rows, {1: 'el'}, 'specialist', alternatives=[('gemma4:12b', helper)])
            self.assertEqual((out[0]['sv'], asked, helper.call_args.args[0]['model']), ('God morgon.', [], 'gemma4:12b'))
            with self.assertRaises(st.UnsupportedTranslation) as caught:
                translate(rows, {1: 'el'}, 'specialist', alternatives=[('gemma4:12b', Mock(return_value=None))])
            self.assertEqual(caught.exception.blocked[0]['reason'], 'translator_unavailable')


def native(start, end, language, probability=.95):
    return {'start': start, 'end': end, 'language': language, 'language_probability': probability}


class Routing(unittest.TestCase):
    def direct(self, observations, total=20., device="cpu"):
        inventory = {'method': language_inventory.METHOD, 'status': 'complete', 'generator_exhausted': True, 'transcribe_calls': 1,
                     'duration_seconds': total, 'input_scope': 'entire_selected_audio_track', 'languages': [], 'language_observations': observations}
        job = {'id': -581}
        fake = SimpleNamespace(CONFIG='/nonexistent', save_asr_trace=Mock())
        with patch.object(region_routing, 'selected_pcm', return_value=(Path('pcm'), total, 'digest')), \
                patch.object(region_routing, 'specialist_regions', side_effect=lambda w, d, units, t, **kw: routing.regions(units, t, **kw)), \
                patch.object(region_routing.model_reuse, 'release_cloud'):
            regions, _ = region_routing.direct_route(fake, job, Path('media'), Mock(), device, inventory, Path('/unused'))
        return regions, job['language_routing']

    def test_map_to_target_permissions_for_all_execution_routes(self):
        for code in sorted(MAP_CODES):
            for target in ('sv','en'):
                decisions=[]
                for device in ('cpu','cuda','cloud'):
                    regions, state=self.direct([native(2.,6.,code)],device=device)
                    pair=registry.translation_support(MODEL,code,target)
                    decisions.append(([(r['language'],r['reader']['id'],r['start'],r['end']) for r in regions],
                                      pair['allowed'], pair['status']))
                    self.assertEqual(pair['allowed'], code in ROUTED)
                self.assertEqual(decisions,[decisions[0]]*3,code)

    def test_every_code_keeps_time_language_and_decision_on_the_direct_route(self):
        for code in sorted(MAP_CODES):
            with self.subTest(code):
                regions, state = self.direct([native(2., 6., code, .97)])
                primary = [r for r in regions if not r.get('alternative_only')]
                self.assertEqual([r['language'] for r in primary], [code])
                self.assertLessEqual(primary[0]['owner_start'], 2.)
                self.assertGreaterEqual(primary[0]['owner_end'], 6.)
                self.assertEqual(state['units'][0]['native_observations'][0]['language_probability'], .97)
                if code in READERS:
                    self.assertEqual(primary[0]['reader']['id'], READERS[code]['id'])
                else:
                    self.assertEqual((primary[0]['reader']['id'], primary[0]['missing_specialist']), (GENERALIST['id'], code))

    def test_what_is_not_decided_keeps_its_reason_and_raw_code(self):
        for observations, reason in (([native(1., 3., 'xx')], 'unknown_language_code'),
                                     ([native(1., 3., 'en'), native(1., 3., 'xx')], 'unknown_language_code'),
                                     ([native(1., 3., 'en'), native(1., 3., 'fr')], 'conflicting_languages'),
                                     ([native(1., 3., 'el', .79)], 'below_language_probability')):
            with self.subTest(reason=reason, count=len(observations)):
                regions, state = self.direct(observations)
                self.assertEqual(regions, [])
                self.assertEqual({u['unconfirmed_reason'] for u in state['units']}, {reason})
                self.assertTrue(all(u['language'] is None for u in state['units']))
        self.assertEqual(self.direct([native(1., 3., 'xx')])[1]['units'][0]['native_observations'][0]['raw_language'], 'xx')

    def test_norwegian_names_are_no_language_switch_but_mandarin_and_cantonese_are(self):
        regions, _ = self.direct([native(2., 4., 'nb'), native(3., 6., 'nn')])
        self.assertEqual([(r['language'], r['reader']['id']) for r in regions], [('no', 'nb-norwegian')])
        both = lambda a, b: [{'start': 2., 'end': 5., 'status': 'candidate', 'language': a}, {'start': 6., 'end': 9., 'status': 'candidate', 'language': b}]
        left, right = routing.regions(both('no', 'nn'), 20.)
        self.assertEqual((left['language'], right['language'], left['owner_end'], right['owner_start']), ('no', 'nn', 5.5, 5.5))
        self.assertGreater(left['end'], right['start'])                 # shared decoding context, audio owned once
        left, right = routing.regions(both('zh', 'yue'), 20.)
        self.assertEqual((left['end'], right['start']), (5.5, 5.5))
        self.assertTrue(routing.language_conflict({'start': 0., 'end': 2., 'native_observations': [native(0., 2., 'yue')]}, 'zh'))

    def test_the_map_keeps_the_raw_code_through_repeated_summaries(self):
        raw = {'start': 0., 'end': 2., 'language': 'nb-NO', 'language_probability': .9, 'text': 'Hei', 'no_speech_prob': .01, 'avg_logprob': -.1}
        other = {**raw, 'language': 'nn'}
        result = language_map.summarize(2., language_map.summarize(2., [raw, other])['readings'])
        self.assertEqual([r.get('raw_language') for r in result['readings']], ['nb-NO', None])
        self.assertEqual([(r['language'], r['status']) for r in result['regions']], [('no', 'candidate')])
        unknown = language_map.observation({**raw, 'language': 'xx'}, 2.)
        self.assertEqual((unknown['language'], unknown['detected_language'], unknown['raw_language'], unknown['status']), (None, 'xx', 'xx', 'uncertain'))


def segment(text, start, end, language, probability=.95):
    return SimpleNamespace(start=start, end=end, text=text, language=language, language_probability=probability, no_speech_prob=.01, avg_logprob=-.2,
                           words=[SimpleNamespace(word=f' {text}', start=start, end=end, probability=.9)])


class Generalist(unittest.TestCase):
    def read(self, passes, **region):
        model = Mock()
        model.transcribe.side_effect = [(iter(segments), SimpleNamespace()) for segments in passes]
        models = Mock(active=model)
        models.create_whisper.return_value = model
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            with wave.open(str(audio), 'wb') as handle:
                handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                handle.writeframes(b'\xe8\x03' * 16000 * 30)
            with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()):
                result = generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', {'start': 10., 'end': 14., 'language': 'en', 'reader': dict(GENERALIST), **region},
                                              Path(folder) / 'c.wav', audio)
        json.dumps(result, allow_nan=False)
        return result, model

    def test_every_known_code_is_read_as_itself(self):
        for code in sorted(MAP_CODES):
            with self.subTest(code):
                result, _ = self.read([[segment('Ord.', 9., 9.5, code)]], language=code, missing_specialist=code, allowed_languages=[code])
                self.assertEqual([(i['text'], i['language']) for i in result['items']], [('Ord.', code)])

    def test_dropped_segments_keep_raw_code_time_text_and_reason(self):
        result, model = self.read([[segment('Hello.', 8.5, 9., 'en'), segment('Hm.', 9.1, 9.4, 'xx'), segment('Merhaba.', 9.5, 10., 'tr', .4),
                                    segment('Sigur.', 10.1, 10.6, 'ro', .9)]], allowed_languages=['en'])
        self.assertEqual([(i['text'], i['language']) for i in result['items']], [('Hello.', 'en'), ('Sigur.', 'ro')])
        self.assertEqual([(r['text'], r.get('raw_language'), r['language'], r['reason']) for r in result['rejected_segments']],
                         [('Hm.', 'xx', None, 'unknown_language_code'), ('Merhaba.', None, 'tr', 'unconfirmed_foreign_language')])
        self.assertAlmostEqual(result['rejected_segments'][0]['start'], 11.1, places=3)        # the time of the whole track
        self.assertEqual(model.transcribe.call_count, 1)

    def test_a_missing_segment_language_needs_a_decoding_told_the_language(self):
        silent = lambda: [segment('Salut.', 9., 9.5, None)]
        result, model = self.read([silent(), silent()], language='fr')
        self.assertEqual([i['language'] for i in result['items']], ['fr'])
        self.assertEqual([c.kwargs['language'] for c in model.transcribe.call_args_list], [None, 'fr'])
        self.assertEqual((result['decoding_language'], result['rejected_segments'][0]['reason']), ('fr', 'segment_language_missing'))
        # In a mixed reading the neighbour's language is never lent to the segment without one.
        result, _ = self.read([[segment('Hello.', 8.5, 9., 'en'), *silent()]])
        self.assertEqual([i['text'] for i in result['items']], ['Hello.'])
        self.assertEqual(result['rejected_segments'][0]['text'], 'Salut.')

    def test_a_confirmed_language_is_not_replaced_by_another_one(self):
        result, _ = self.read([[segment('Hei.', 8.5, 9., 'nn'), segment('Hej.', 9.1, 9.5, 'da')]], language='no', missing_pack='no', allowed_languages=['no'])
        self.assertEqual([(i['text'], i['language']) for i in result['items']], [('Hei.', 'no')])
        self.assertEqual(result['rejected_segments'][0]['reason'], 'other_language_than_confirmed')


class Protection(unittest.TestCase):
    def test_only_a_verified_basis_protects_a_copy(self):
        for basis, status in (('specialist', 'verified_original'), ('generalist', 'unverified_copy'), ('judgment', 'unverified_copy')):
            with self.subTest(basis):
                (row,), asked = translate([spoken(1)], {1: 'sv'}, basis)
                self.assertEqual((row['sv'], asked), (row['source'], []))
                self.assertTrue(st.same_language_copy(row, 'sv'))
                self.assertEqual(st.original_status(row, 'sv')[0], status)
                self.assertIs(st.protected_original(row, 'sv'), status == 'verified_original')
                self.assertIs(st.protected_original(row, 'en'), False)

    def test_wrong_guess_sv_or_en_never_hides_the_row(self):
        for target in ('sv', 'en'):
            (row,), _ = translate([spoken(1, 'Wo bist du?', 'de')], {1: target}, 'judgment', target=target)
            self.assertEqual(st.original_status(row, target), ('unverified_copy', ['language_not_confirmed', 'observed_language_differs']))
            self.assertEqual(row['translation_origins'][target]['observed_language'], 'de')

    def test_verified_speech_loses_protection_when_anything_it_rests_on_changes(self):
        (row,), _ = translate([spoken(1)], {1: 'sv'}, 'specialist')
        changes = {'conflict': {'source_conflict': True}, 'unclear': {'source_unclear': True}, 'language': {'source_language': 'no'},
                   'target': {'sv': 'Annat.'}, 'source': {'source': 'Annat.', 'sv': 'Annat.'}, 'asr': {'asr_source_sha256': 'x'}, 'id': {'id': 2}}
        for name, change in changes.items():
            with self.subTest(name):
                self.assertFalse(st.protected_original({**row, **change}, 'sv'))
        bare = {k: v for k, v in spoken(1).items() if k != 'asr_source_sha256'}
        (row,), _ = translate([bare], {1: 'sv'}, 'specialist')
        self.assertFalse(st.protected_original(row, 'sv'))              # no link to the audio at all

    def test_verified_punctuation_keeps_the_link_but_a_changed_figure_does_not(self):
        def presented(before, after):
            return {**spoken(1, before), 'source': after, 'source_before_punctuation': before, 'punctuated_source': after}
        for before, after, current in (('hej på dig', 'Hej på dig.', True), ('det kostar 15 euro', 'Det kostar 50 euro.', False),
                                       ('det kostar 1.5 euro', 'Det kostar 1,5 euro.', False), ('hej på dig', 'Hej på er.', False)):
            with self.subTest(after):
                (row,), _ = translate([presented(before, after)], {1: 'sv'}, 'specialist')
                self.assertIs(st.protected_original(row, 'sv'), current)

    def test_a_retry_replaces_the_decision_and_keeps_the_first(self):
        (row,), _ = translate([spoken(1)], {1: 'sv'}, 'specialist')
        (again,), _ = translate([row], {1: 'en'}, 'judgment', refused={1: ['Gammal.']})
        self.assertFalse(st.protected_original(again, 'sv'))
        self.assertEqual(again['translation_origins']['sv']['previous_attempts'][0]['language_basis'], 'specialist')


class WorkerDecisions(unittest.TestCase):
    def run_rows(self, rows, guess='en', job=None, **options):
        guesses, requests = [], []
        job = job if job is not None else {'id': -581}

        def call(request):
            if str(request.get('system', '')).startswith('Identify the language'):
                guesses.append(json.loads(request['prompt'])['source'])
                return {'done_reason': 'stop', 'response': json.dumps({'language': guess})}
            requests.append(request)
            return {'done_reason': 'stop', 'response': 'Översatt text.'}
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'call_ollama', side_effect=call), \
                patch.object(worker, 'alternative_translators', return_value=[]), patch.object(worker, 'check_cancelled'):
            try:
                return worker.translate_specialist(job, rows, **options), job, guesses, requests
            except st.UnsupportedTranslation as error:
                return error, job, guesses, requests

    def test_a_changed_generalist_text_is_a_judgment_and_never_protected(self):
        fresh = spoken(1, 'Vad är klockan?', 'sv', GENERALIST['id'])
        out, job, guesses, _ = self.run_rows([fresh, {**fresh, 'id': 2, 'source': 'Ändrad text.'}], guess='sv')
        self.assertEqual([r['translation_origins']['sv']['language_basis'] for r in out], ['generalist', 'judgment'])
        self.assertEqual(guesses, ['Ändrad text.'])
        self.assertEqual((job['protected_original_ids']['sv'], job['spoken_swedish_ids']), ([], []))

    def test_confirmed_words_win_over_the_guess_and_reach_the_neighbour_cache(self):
        row = {'id': 1, 'start': 1., 'end': 2., 'source': 'Wo bist du?', 'confirmed_source_words': ['Wo', 'bist', 'du'], 'confirmed_language': 'de'}
        out, job, guesses, _ = self.run_rows([row], guess='en')
        self.assertEqual((guesses, out[0]['translation_origins']['sv']['language_basis']), ([], 'confirmed_words'))
        self.assertEqual(job['_standard_translation_languages'][1]['language'], 'de')
        out, job, guesses, _ = self.run_rows([{**row, 'source': 'Where are you?'}], guess='en')
        self.assertEqual((guesses, job['_standard_translation_languages'][1]['language']), (['Where are you?'], 'en'))

    def test_real_swedish_speech_is_protected_and_stale_ids_go(self):
        job = {'id': -581, 'spoken_swedish_ids': [1, 2], 'protected_original_ids': {'sv': [2]}}
        rows = [spoken(1), spoken(2, 'Hello there.', 'en', 'parakeet-en-v2')]
        out, job, guesses, requests = self.run_rows(rows, job=job)
        self.assertEqual((guesses, len(requests)), ([], 1))
        self.assertEqual((out[0]['sv'], job['protected_original_ids']['sv'], job['spoken_swedish_ids']), (rows[0]['source'], [1], [1]))

    def test_an_unsupported_language_is_never_guessed_away_and_the_rest_is_kept(self):
        rows = [spoken(1, 'Hello there.', 'en', 'parakeet-en-v2'), spoken(2, 'Καλημέρα.', 'el', GENERALIST['id'])]
        error, job, guesses, requests = self.run_rows(rows, guess='en')
        self.assertIsInstance(error, st.UnsupportedTranslation)
        self.assertEqual((guesses, len(requests)), ([], 1))
        blocked = job['translation_blocked']['sv']
        self.assertEqual((blocked['completed_ids'], [(b['id'], b['source'], b['language_basis']) for b in blocked['rows']]), ([1], [(2, 'el', 'generalist')]))
        self.assertEqual(job['file_outcomes']['sv'], 'blocked')
        json.dumps(job)
        _, job, _, _ = self.run_rows(rows[:1], job=job)
        self.assertNotIn('sv', job['translation_blocked'])


if __name__ == '__main__':
    unittest.main()
