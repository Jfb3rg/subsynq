import itertools, os, sys, unittest
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in ('app', 'ai')]
import language_evidence as le
import language_regions as lr

SUPPORTED = {'de', 'fr', 'en', 'es', 'no', 'nn', 'ta', 'sv'}


def unit(**kw):
    base = {'start': 0., 'end': 1., 'status': 'unresolved', 'strict_vad_speech': True, 'vad_speech': True}
    base.update(kw)
    return base


def reading(word):
    return {'specialist': word, 'qwen': word, 'v2': word}


class Candidates(unittest.TestCase):
    def test_four_candidates_are_ranked_before_the_limit(self):
        for a,b,c,d in itertools.permutations(('de', 'fr', 'es', 'sv')):
            # An observation too short to veto another language can still name a candidate.
            native = dict(start=0., end=.1, language=d, language_probability=.99)
            u = unit(qwen={'language': a}, whisper={'language': b, 'probability': .55},
                     third={'language': c, 'probability': .55}, native_observations=[native])
            found = le.candidate_languages(u, SUPPORTED)
            self.assertEqual(found[0], d)
            self.assertEqual(len(found), le.MAXIMUM_CANDIDATES)
            u['native_observations'] *= 4
            self.assertEqual(le.language_support(u)[d][0], 1)
            self.assertEqual(le.candidate_languages(u, SUPPORTED), found)

    def test_more_models_rank_first(self):
        u = unit(qwen={'language': 'fr'}, whisper={'language': 'de', 'probability': .9}, third={'language': 'de', 'probability': .6})
        self.assertEqual(le.candidate_languages(u, SUPPORTED)[0], 'de')


class Taxi(unittest.TestCase):
    def test_equal_taxi_equal_support_stays_unresolved_in_any_order(self):
        for order in (('de', 'fr'), ('fr', 'de')):
            u = unit(whisper={'language': 'fr', 'probability': .9}, third={'language': 'de', 'probability': .9})
            readings = {lang: reading('Taxi') for lang in order}
            result = le.decide_evidence(u, readings)
            self.assertEqual(result['status'], 'unresolved', order)
            self.assertEqual(result['word_evidence'].get('tie'), 'equal_words_equal_support')

    def test_equal_taxi_stronger_support_wins_regardless_of_order(self):
        for order in (('de', 'fr'), ('fr', 'de')):
            u = unit(qwen={'language': 'fr'}, whisper={'language': 'fr', 'probability': .9}, third={'language': 'de', 'probability': .9})
            result = le.decide_evidence(u, {lang: reading('Taxi') for lang in order})
            self.assertEqual((result['status'], result['language']), ('candidate', 'fr'), order)


class ConflictRule(unittest.TestCase):
    def test_english_native_conflict_unchanged(self):
        native = [{'language': 'sv', 'language_probability': .95}]
        r = lr.decide(unit(native_observations=native), {'language': 'en'}, {'language': 'en', 'probability': .95})
        self.assertEqual(r['status'], 'unresolved')

    def test_agreement_without_conflict_still_passes(self):
        for lang in ('en', 'de', 'ta'):
            r = lr.decide(unit(), {'language': lang}, {'language': lang, 'probability': .95})
            self.assertEqual(r['status'], 'candidate', lang)


class NorwegianTamil(unittest.TestCase):
    def test_aliases_count_as_same_language_support(self):
        u = unit(whisper={'language': 'no', 'probability': .9}, third={'language': 'nb', 'probability': .9})
        self.assertEqual(le.language_support(u)['no'][0], 2)

    def test_nn_and_no_kept_separate(self):
        u = unit(whisper={'language': 'nn', 'probability': .9}, third={'language': 'no', 'probability': .9})
        support = le.language_support(u)
        self.assertEqual((support['nn'][0], support['no'][0]), (1, 1))

    def test_one_word_no_nn_equal_support_not_chosen_by_order(self):
        for order in (('no', 'nn'), ('nn', 'no')):
            u = unit(whisper={'language': 'nn', 'probability': .9}, third={'language': 'no', 'probability': .9})
            result = le.decide_evidence(u, {lang: reading('Takk') for lang in order})
            self.assertEqual(result['status'], 'unresolved', order)

    def test_one_word_tamil_with_evidence(self):
        u = unit(qwen={'language': 'ta'}, whisper={'language': 'ta', 'probability': .9})
        result = le.decide_evidence(u, {'ta': reading('வணக்கம்')})
        self.assertEqual((result['status'], result['language']), ('candidate', 'ta'))


if __name__ == '__main__':
    unittest.main()
