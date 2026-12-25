import importlib
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = ['/app', '/ai', str(ROOT/'app'), str(ROOT/'ai')]
import word_check as c


def words(text, start=1., end=2.):
    tokens = text.split()
    step = (end-start)/len(tokens)
    return [dict(text=t, start=round(start+i*step, 3), end=round(start+(i+1)*step, 3)) for i, t in enumerate(tokens)]


def cue(text='han kom hjem', lang='no', start=1., end=2., **extra):
    return dict(id=1, start=start, end=end, source=text, source_language=lang, source_reader='nb-norwegian',
                asr_words=words(text, start, end), **extra)


WORKER = NS(QWEN_TO_WHISPER={'english': 'en', 'swedish': 'sv'})


def piano(result):
    module = ModuleType('pianissimo_reader')
    module.witness = Mock(return_value=result)
    return patch.dict(sys.modules, pianissimo_reader=module)


class Setting(unittest.TestCase):
    def reload(self, env):
        with patch.dict(os.environ, env, clear=False):
            for key in ('SUBSYNQ_WORD_CHECK', 'SUBSYNQ_WORD_GUARD'):
                if key not in env:
                    os.environ.pop(key, None)
            importlib.reload(c)
            return c.MODE, c.GUARD

    def tearDown(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('SUBSYNQ_WORD_GUARD', None)
            os.environ.pop('SUBSYNQ_WORD_CHECK', None)
            importlib.reload(c)

    def test_guard_off_keeps_old_modes(self):
        self.assertEqual(self.reload({}), ('off', False))
        self.assertEqual(self.reload({'SUBSYNQ_WORD_CHECK': 'report'}), ('report', False))

    def test_guard_gives_apply(self):
        self.assertEqual(self.reload({'SUBSYNQ_WORD_GUARD': '1'}), ('apply', True))
        self.assertEqual(self.reload({'SUBSYNQ_WORD_GUARD': '1', 'SUBSYNQ_WORD_CHECK': 'report'}),
                         ('report', True))
        self.assertEqual(self.reload({'SUBSYNQ_WORD_GUARD': 'yes'}), ('off', False))


class Witness(unittest.TestCase):
    def test_whisper_variants_are_one_family(self):
        self.assertEqual({c.family(n) for n in ('whisper-large-v2', 'whisper-large-v3', 'nb-norwegian')},
                         {'whisper'})
        self.assertEqual(c.family('pianissimo'), 'parakeet')
        self.assertNotEqual(c.family('qwen3-asr'), 'whisper')

    @patch.dict('os.environ', SUBSYNQ_PIANO='1')
    def test_norwegian_uses_pianissimo_never_qwen(self):
        with piano({}):
            for lang in ('no', 'nn', 'nb'):
                self.assertEqual(c.choose_witness(WORKER, lang), ('pianissimo', 'parakeet'))
        with patch.dict(sys.modules, pianissimo_reader=None):
            self.assertEqual(c.choose_witness(WORKER, 'no'), (None, 'witness_missing'))

    def test_other_languages(self):
        self.assertEqual(c.choose_witness(WORKER, 'en'), ('qwen3-asr', 'qwen'))
        self.assertEqual(c.choose_witness(WORKER, 'fi'), (None, 'no_language_witness'))

    def test_piano_empty_or_cpu_is_unavailable(self):
        models = Mock()
        with piano({'reason': 'model_unavailable'}):
            with self.assertRaises(c.WitnessUnavailable) as error:
                c.read_witness(WORKER, {'id': 1}, models, c.LOCAL_GPU, 'pianissimo', 'clip.wav')
            self.assertEqual(error.exception.code, 'model_unavailable')
        with piano({'text': 'han kom heim', 'language': 'no', 'device': 'cpu'}):
            with self.assertRaises(c.WitnessUnavailable) as error:
                c.read_witness(WORKER, {'id': 1}, models, 'cloud-a100', 'pianissimo', 'clip.wav')
            self.assertEqual(error.exception.code, 'witness_device_mismatch')
        with piano({'text': 'han kom heim', 'language': 'nn','device':c.LOCAL_GPU}) as _:
            out = c.read_witness(WORKER, {'id': 1}, models, c.LOCAL_GPU, 'pianissimo', 'clip.wav')
            self.assertEqual(out['language'], 'no')
            sys.modules['pianissimo_reader'].witness.assert_called_once_with(WORKER, {'id': 1}, c.LOCAL_GPU, 'clip.wav')
        models.qwen.assert_not_called()


class Ranking(unittest.TestCase):
    def test_unflagged_risks_and_one_word(self):
        rows = [cue('hei', start=0., end=.5),
                cue('ja', start=10., end=10.5, source_unclear=True),
                cue('det var fint', start=20., end=21.),
                cue('vi går nå', lang='sv', start=21.5, end=22.5),
                cue('kom igjen', start=23., end=24.)]
        rows[0]['asr_words'][0]['probability'] = .2
        ranked = c.guard_candidates(rows, {'units': [dict(start=21., end=23., language='norwegian')]})
        self.assertEqual([(i, r) for _, i, r in ranked], [(1, 'conflict'), (3, 'language')])
        rows[1]['confirmed_source_words'] = True
        self.assertEqual([i for _, i, _ in c.guard_candidates(rows, {})], [3])

    def test_select_caps_type_and_spreads_sections(self):
        rows = [cue(start=10.*k, end=10.*k+1, source_unclear=True) for k in range(6)]
        rows += [cue(start=400., end=401., source_unclear=True)]
        rows += [cue(start=500.+k, end=500.6+k, lang='sv') for k in (0, 3)]
        ranked = c.guard_candidates(rows, {'units': [dict(start=490., end=510., language='norwegian')]})
        chosen = c.select(ranked, rows, 6)
        reasons = [r for _, _, r in chosen]
        self.assertLessEqual(reasons.count('conflict'), 2)
        self.assertIn(6, [i for _, i, _ in chosen])
        self.assertEqual(reasons.count('language'), 2)
        self.assertEqual(c.select(ranked, rows, 0), [])


class Replacement(unittest.TestCase):
    def propose(self, old='han kom hjem', new='han kom heim', *, lang='no', other=None, fam='parakeet',
                timing=None, rows=None, **extra):
        row = cue(old, **extra)
        times = words(new) if timing is None else timing
        answer = dict(text=new if other is None else other, language=lang)
        return c.guard_replacement(row, rows or [row], (new, lang, times), answer, 'pianissimo', fam)

    def test_accepts_single_word_with_two_families_and_own_times(self):
        proposal, why = self.propose()
        self.assertIsNone(why)
        self.assertEqual(proposal['source'], 'han kom heim')
        self.assertEqual(proposal['word_evidence']['families'], ['whisper', 'parakeet'])
        self.assertEqual(proposal['word_evidence']['position'], 2)

    def test_rejections(self):
        self.assertEqual(self.propose(fam='whisper')[1], 'same_family')
        self.assertEqual(self.propose(other='han kom hjemme')[1], 'disagreement')
        self.assertEqual(self.propose(lang='sv')[1], 'language_change')
        self.assertEqual(self.propose(new='han kom aldri')[1], 'semantic_hazard')
        self.assertEqual(self.propose(new='han kom 2')[1], 'semantic_hazard')
        self.assertEqual(self.propose(new='han kom Oslo')[1], 'semantic_hazard')
        self.assertEqual(self.propose(new='han gikk heim')[1], 'phrase_change')
        self.assertEqual(self.propose(new='han kom heim nå')[1], 'phrase_change')
        self.assertEqual(self.propose(timing=[])[1], 'phrase_change')
        shifted = words('han kom heim')
        shifted[2] = dict(text='heim', start=1.1, end=1.3)
        shifted[1] = dict(text='kom', start=1.0, end=1.1)
        shifted[0] = dict(text='han', start=.9, end=1.0)
        self.assertEqual(self.propose(timing=shifted)[1], 'timing')
        self.assertEqual(self.propose(song=True)[1], 'music')
        self.assertEqual(self.propose(alternatives=['x'])[1], 'protected')
        neighbour = cue('noe annet', start=1.5, end=2.5)
        row = cue()
        self.assertEqual(c.guard_replacement(row, [row, neighbour], ('han kom heim', 'no', words('han kom heim')),
                                             dict(text='han kom heim', language='no'), 'pianissimo',
                                             'parakeet')[1], 'timing')


class Apply(unittest.TestCase):
    def test_apply_once_and_respect_review(self):
        row = cue()
        proposal, _ = c.guard_replacement(row, [row], ('han kom heim', 'no', words('han kom heim')),
                                          dict(text='han kom heim', language='no'), 'pianissimo', 'parakeet')
        with patch.object(c, 'GUARD', True), patch.object(c, 'MODE', 'apply'):
            record = dict(status='candidate')
            job = {'_word_proposals': {c.fingerprint(row): (proposal, record)}}
            self.assertEqual(c.apply(job, [row], {1}), [])
            self.assertEqual((record['status'], row['source']), ('not_applied', 'han kom hjem'))
            record = dict(status='candidate')
            job = {'_word_proposals': {c.fingerprint(row): (proposal, record)}}
            self.assertEqual(c.apply(job, [row], set()), [])
            self.assertEqual(record['status'], 'report_only')
            record = dict(status='candidate', verified_support={'mode':'verified'})
            job = {'_word_proposals': {c.fingerprint(row): (proposal, record)}}
            self.assertEqual(c.apply(job, [row], set()), [1])
            self.assertEqual((row['source'], row['word_invalidated'], record['status']),
                             ('han kom heim', True, 'applied'))
            self.assertEqual(c.apply(job, [row], set()), [])

    def test_stale_row_is_not_changed(self):
        row = cue()
        proposal, _ = c.guard_replacement(row, [row], ('han kom heim', 'no', words('han kom heim')),
                                          dict(text='han kom heim', language='no'), 'pianissimo', 'parakeet')
        with patch.object(c, 'GUARD', True), patch.object(c, 'MODE', 'apply'):
            record = dict(status='candidate')
            job = {'_word_proposals': {c.fingerprint(row): (proposal, record)}}
            row['source'] = 'han kom hjem igjen'
            self.assertEqual(c.apply(job, [row], set()), [])
            self.assertEqual(record['status'], 'not_applied')


class Guarded(unittest.TestCase):
    def test_witness_failure_is_visible_and_never_qwen(self):
        row = cue()
        rec = dict(witness='pianissimo', witness_family='parakeet', status='unconfirmed')
        models = Mock()
        with piano({'reason': 'gpu_unverified'}), patch.object(c, 'GUARD', True), patch.object(c, 'MODE', 'apply'):
            c.guarded(WORKER, {'id': 1}, models, c.LOCAL_GPU, [row], row, rec, 'clip.wav',
                      ('han kom heim', 'no', words('han kom heim')))
        self.assertEqual((rec['status'], rec['witness_reason']), ('witness_unavailable', 'gpu_unverified'))
        models.qwen.assert_not_called()

    def test_agreeing_witness_creates_candidate(self):
        row = cue()
        rec = dict(witness='pianissimo', witness_family='parakeet', status='unconfirmed')
        job = {'id': 1}
        with piano({'text': 'Han kom heim.', 'language': 'no','device':'cloud-a100'}), patch.object(c, 'MODE', 'apply'):
            c.guarded(WORKER, job, Mock(), 'cloud-a100', [row], row, rec, 'clip.wav',
                      ('han kom heim', 'no', words('han kom heim')))
        self.assertEqual(rec['status'], 'candidate')
        self.assertIn(c.fingerprint(row), job['_word_proposals'])
        self.assertEqual(row['source'], 'han kom hjem')


if __name__ == '__main__':
    unittest.main()
