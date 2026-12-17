from unittest import TestCase
import ctc_alignment_probe as probe


class CTCAlignmentProbeTests(TestCase):
    def test_spanish_accents_and_source_offsets_are_retained(self):
        text='¡Sí,  qué día!'
        vocab={c:i for i,c in enumerate('síquéd a|')}
        ids,words=probe.targets(text,vocab,str.casefold,vocab['|'])
        self.assertEqual([w['text'] for w in words],['¡Sí,','qué','día!'])
        self.assertTrue(all(text[w['source_start']:w['source_end']]==w['text'] for w in words))
        self.assertEqual(ids.count(vocab['|']),2)

    def test_normalization_does_not_replace_original_words(self):
        vocab={c:i for i,c in enumerate('cafe')}
        ids,words=probe.targets('Café!',vocab,lambda s:'cafe')
        self.assertEqual(words[0]['text'],'Café!')
        self.assertEqual(words[0]['normalized'],'cafe')

    def test_numbers_and_unsupported_letters_are_not_silently_deleted(self):
        for text in ('café','5','word5'):
            with self.subTest(text=text),self.assertRaises(ValueError):
                probe.targets(text,{c:i for i,c in enumerate('wordcafe')},str.casefold)

    def test_empty_normalized_spoken_word_is_rejected(self):
        with self.assertRaises(ValueError):probe.targets('தமிழ்',{'a':0},lambda s:'')

    def test_punctuation_only_does_not_create_an_unspoken_target(self):
        ids,words=probe.targets('word ... word',{'w':1,'o':2,'r':3,'d':4},str.casefold)
        self.assertEqual(len(words),2)
        self.assertEqual(len(ids),8)
