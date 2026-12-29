"""Changing sampling parameters cannot resolve a lost delivery receipt."""
import test_586_transport as transport_cases


class Sampling(transport_cases.Base):
    def test_new_seed_after_lost_reply_is_still_the_same_question(self):
        engine = self.engine('close', transport_cases.good())
        for seed in (11, 21, 31):
            with self.assertRaises(RuntimeError):
                self.ask(options={'seed': seed})
        self.assertEqual(len(engine.questions), 1)
        self.assertEqual(self.ask('different', options={'seed': 31})['response'], 'Hej.')
        self.assertEqual(len(engine.questions), 2)

    def test_new_seed_after_complete_answer_remains_allowed(self):
        engine = self.engine(transport_cases.good(), transport_cases.good())
        for seed in (11, 21):
            self.assertEqual(self.ask(options={'seed': seed})['response'], 'Hej.')
        self.assertEqual(len(engine.questions), 2)
