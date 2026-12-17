from unittest import TestCase
import v2_timing_support as candidate


def words(a,b):
    return [{'text':'First','start':a[0],'end':a[1]},{'text':'word.','start':b[0],'end':b[1]}]


class V2TimingSupportTests(TestCase):
    def test_native_times_win_when_valid_even_when_v2_is_bad(self):
        result=candidate.support('First word.',words((1.,2.),(2.,3.)),words((1.,1.),(1.,1.)),5.)
        self.assertEqual(result['v2_units'],0)
        self.assertEqual([(w['start'],w['end']) for w in result['reading']['items']],[(1.,2.),(2.,3.)])
        self.assertFalse(result['word_approval'])

    def test_v2_can_supply_a_missing_span_without_changing_any_word_or_time(self):
        result=candidate.support('First word.',words((1.,1.),(2.,3.)),words((1.,1.5),(2.,2.5)),5.)
        self.assertEqual(result['v2_units'],1)
        self.assertEqual(result['reading']['text'],'First word.')
        self.assertEqual([(w['start'],w['end']) for w in result['reading']['items']],[(1.,1.5),(2.,3.)])

    def test_conflict_missing_words_both_zero_and_out_of_bounds_remain_failures(self):
        for native,v2 in [(words((1.,2.9),(3.,3.)),words((1.,1.),(2.,2.5))),
                          (words((1.,1.),(2.,3.)),words((1.,1.),(2.,3.))),
                          (words((1.,1.),(2.,3.)),words((1.,8.),(8.,9.))),
                          (words((1.,2.),(2.,3.)),[{'text':'Wrong','start':1.,'end':2.}])]:
            with self.subTest(native=native,v2=v2),self.assertRaises(ValueError):
                candidate.support('First word.',native,v2,5.)

    def test_complete_path_can_choose_earlier_v2_span_to_avoid_a_later_dead_end(self):
        result=candidate.support('First word.',words((1.,3.),(3.,3.)),words((1.,2.),(2.,2.5)),5.)
        self.assertEqual(result['v2_units'],2)
        self.assertEqual([(w['start'],w['end']) for w in result['reading']['items']],[(1.,2.),(2.,2.5)])

    def test_common_units_may_not_hide_whole_zero_words_by_merging_a_phrase(self):
        with self.assertRaises(ValueError):
            candidate.support('First word.',words((1.,1.),(2.,3.)),[{'text':'First word.','start':1.,'end':3.}],5.)

    def test_existing_alignment_can_contribute_only_its_real_valid_spans(self):
        def items(spans):return [{'text':w,'start':s,'end':e} for w,(s,e) in zip(('First','second','third.'),spans)]
        native=items([(1.,1.4),(2.,2.),(3.,3.)]);v2=items([(1.,1.),(2.,2.4),(3.,3.)])
        extra=items([(1.,1.),(2.,2.),(3.,3.4)])
        with self.assertRaises(ValueError):candidate.support('First second third.',native,v2,5.)
        result=candidate.support('First second third.',native,v2,5.,existing_alignment=extra)
        self.assertEqual(result['timing_units_by_model'],{'native':1,'v2':1,'qwen3-forced-aligner':1})
        self.assertEqual([(w['start'],w['end']) for w in result['reading']['items']],[(1.,1.4),(2.,2.4),(3.,3.4)])
