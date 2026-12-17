from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from full_track_whisper import aligned_prompt_history, unalignable_words


def word(text, start=0., end=1.):
    return SimpleNamespace(word=text,start=start,end=end)


class PromptHistoryTests(unittest.TestCase):
    def model(self, windows, fail=False):
        model=SimpleNamespace()
        model.get_prompt=Mock(side_effect=lambda tokenizer,previous_tokens,**kwargs:list(previous_tokens))
        emitted=[]
        def generate():
            for index,(previous,words) in enumerate(windows):
                model.get_prompt('tokenizer',previous,prefix='prefix',hotwords='hint')
                row=SimpleNamespace(start=float(index),end=index+1.,words=words,seek=index,
                                    text=''.join(w.word for w in words))
                emitted.append(row)
                yield row
            if fail:raise RuntimeError('native failed')
        model.generate_segments=generate
        return model,emitted

    def test_bad_word_times_reset_future_prompt_but_keep_every_native_object(self):
        bad=word(' copied',1.,1.)
        model,emitted=self.model([([], [word(' copied')]),([1,2],[bad]),
                                 ([1,2,3,4],[word(' next')]),([1,2,3,4,5],[word(' after')])])
        prompt,generation=model.get_prompt,model.generate_segments
        with aligned_prompt_history(model) as history:
            rows=list(model.generate_segments())
        self.assertEqual(rows,emitted)
        self.assertIs(rows[1].words[0],bad)
        self.assertEqual([c.args[1] for c in prompt.call_args_list],[[],[1,2],[],[5]])
        self.assertEqual(history.events,[{'reason':'repeated_unalignable_native_word','previous_tokens_discarded':4,
                                          'segment_start':1.,'segment_end':2.}])
        self.assertIs(model.get_prompt,prompt);self.assertIs(model.generate_segments,generation)
        self.assertTrue(all(c.kwargs=={'prefix':'prefix','hotwords':'hint'} for c in prompt.call_args_list))

    def test_timed_repeated_speech_keeps_context(self):
        model,_=self.model([([], [word(' Yes.')]),([1],[word(' Yes.')]),([1,2],[word(' Yes.')])])
        prompt=model.get_prompt
        with aligned_prompt_history(model) as history:list(model.generate_segments())
        self.assertEqual([c.args[1] for c in prompt.call_args_list],[[],[1],[1,2]])
        self.assertEqual(history.events,[])

    def test_zero_time_fragment_is_covered_by_the_native_contracted_word(self):
        self.assertFalse(unalignable_words([word(' qu',1.,1.),word("'il",1.,1.4)]))
        self.assertFalse(unalignable_words([word(' Hello'),word('!',1.,1.)]))
        self.assertTrue(unalignable_words([word(' whole',1.,1.),word(' next',1.,1.4)]))

    def test_native_prompt_reset_does_not_leave_an_offset_in_the_new_history(self):
        model,_=self.model([([], [word(' same')]),([1],[word(' same',1.,1.)]),
                             ([1,2],[word(' next')]),([],[word(' reset')]),([9],[word(' after')])])
        prompt=model.get_prompt
        with aligned_prompt_history(model):list(model.generate_segments())
        self.assertEqual([c.args[1] for c in prompt.call_args_list],[[],[1],[],[],[9]])

    def test_an_isolated_alignment_error_keeps_the_previous_context(self):
        model,_=self.model([([], [word(' French')]),([1],[word(' different',1.,1.)]),
                             ([1,2],[word(' after')])])
        prompt=model.get_prompt
        with aligned_prompt_history(model) as history:list(model.generate_segments())
        self.assertEqual([c.args[1] for c in prompt.call_args_list],[[],[1],[1,2]])
        self.assertEqual(history.events,[])

    def test_exception_restores_both_native_methods(self):
        model,_=self.model([([], [word(' bad',1.,1.)])],fail=True)
        prompt,generation=model.get_prompt,model.generate_segments
        with self.assertRaises(RuntimeError):
            with aligned_prompt_history(model):list(model.generate_segments())
        self.assertIs(model.get_prompt,prompt);self.assertIs(model.generate_segments,generation)

    def test_invalid_times_and_punctuation_do_not_get_a_fake_time(self):
        for start,end in [(float('nan'),1.),(1.,float('inf')),(2.,1.)]:
            self.assertTrue(unalignable_words([word(' broken',start,end)]))
        self.assertFalse(unalignable_words([]))
        self.assertFalse(unalignable_words([word('...',1.,1.)]))
