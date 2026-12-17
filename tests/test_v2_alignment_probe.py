from unittest import TestCase
import v2_alignment_probe as probe


class V2AlignmentProbeTests(TestCase):
    def test_exact_text_and_all_word_positions_survive_natural_crops(self):
        text="Bonjour,  qu'est-ce que tu fais ?\nEncore ici."
        words=["Bonjour,","qu'est-ce","que","tu","fais","?","Encore","ici."]
        items=[{'text':w,'start':float(i),'end':float(i)+.7} for i,w in enumerate(words)]
        result=probe.chunks(text,items,15.,lambda text:list(text))
        self.assertEqual(''.join(c['text'] for c in result),text)
        self.assertTrue(all(0<=c['start']<c['end']<=15 for c in result))

    def test_long_text_is_split_using_specialist_boundaries_not_word_ratios(self):
        text=' '.join('word'+str(i) for i in range(50))
        hints=[{'text':'word'+str(i),'start':float(i*2),'end':float(i*2)+.5} for i in range(50)]
        result=probe.chunks(text,hints,100.,lambda text:text.split())
        self.assertEqual(''.join(c['text'] for c in result),text)
        self.assertTrue(all(c['end']-c['start']<=30 for c in result))
        with self.assertRaises(ValueError):probe.chunks(text,[],100.,lambda text:text.split())

    def test_zero_length_native_hints_never_become_output_times(self):
        text='A word.'
        result=probe.chunks(text,[{'text':'A','start':1.,'end':1.},
                                {'text':'word.','start':1.,'end':2.}],5.,lambda text:text.split())
        self.assertEqual(result,[{'text':text,'start':.25,'end':2.75}])
        self.assertNotIn('items',result[0])

    def test_bad_hints_and_changed_words_cannot_silently_locate_text(self):
        for hints in ([{'text':'other','start':1.,'end':2.}],
                      [{'text':'word','start':-1.,'end':2.}],
                      [{'text':'word','start':2.,'end':1.}],
                      [{'text':'word','start':1.,'end':51.}],
                      [{'text':'word','start':float('nan'),'end':2.}]):
            with self.subTest(hints=hints),self.assertRaises(ValueError):
                probe.chunks('word',hints,10.,lambda text:text.split())

    def test_unicode_marks_and_cjk_are_preserved_for_specialists(self):
        for text in ('தமிழ் வணக்கம்.','हिंदी नमस्ते।','你好世界。','こんにちは。'):
            result=probe.chunks(text,[{'text':text,'start':1.,'end':2.}],5.,lambda text:list(text))
            self.assertEqual(result[0]['text'],text)

    def test_opening_punctuation_does_not_glue_words_and_input_crops_do_not_overlap(self):
        words=['¿Palabra'+str(i)+'?' for i in range(45)]
        text=' '.join(words)
        hints=[{'text':w,'start':float(i),'end':float(i)+.8} for i,w in enumerate(words)]
        result=probe.chunks(text,hints,50.,lambda text:text.split())
        self.assertEqual(''.join(c['text'] for c in result),text)
        self.assertGreater(len(result),1)
        self.assertTrue(all(a['end']<=b['start'] for a,b in zip(result,result[1:])))
