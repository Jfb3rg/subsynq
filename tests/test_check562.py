import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tests'), str(ROOT/'tools'), str(ROOT/'app')]
import model_load_check as gate
import test_check560 as fx

TOKEN = gate.TOKEN_COUNT

PLAIN = dict(engine_measured=7, input_confirmed=7)
RAISED = dict(engine_measured=7, input_confirmed=6)  # the fixture adds ctx_raised=ctx_confirmed=1


def s561(**changes):
    return fx.on(**changes)


def s562(token='0', **changes):
    return dict(fx.on(**changes), **{TOKEN: token})


def metrics(*parts):
    merged = {}
    for part in parts:
        merged.update(part)
    return merged


class Base(fx.Base):
    def exact(self, **kw):
        s = self.series('562/562')
        kw.setdefault('metrics', (PLAIN, metrics(RAISED, dict(count_exact=5, count_unknown=0))))
        s.make(s562(VERIFY_INPUT='1'), s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'), **kw)
        return s

    def candidate(self, b=None, **kw):
        s = self.series('561/562')
        kw.setdefault('metrics', (PLAIN, metrics(RAISED, dict(count_exact=4))))
        s.make(s561(VERIFY_INPUT='1'), b or s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'), **kw)
        return s

    def reasons(self, series, trial):
        return series.check(trial)['reasons']


class Pairs(Base):
    def test_registered_versions(self):
        self.assertEqual(gate.PAIRS['561/562'], ('0.8.561', '0.8.562'))
        self.assertEqual(gate.PAIRS['562/562'], ('0.8.562', '0.8.562'))
        for pair in ('558/559', '559/560', '560/560', '559/561', '560/561', '561/561'):
            self.assertIn(pair, gate.PAIRS)  # earlier pairs kept

    def test_trials_belong_to_their_pair(self):
        s = self.exact()
        for trial in ('baseline', 'candidate', 'text', 'unknown'):
            self.invalid('series', s, trial)
        t = self.candidate()
        for trial in ('gemma_exact', 'token_shadow', 'combined', 'gemma_ctx'):
            self.invalid('series', t, trial)
        for pair in ('560/560', '561/561'):
            u = self.series(pair)
            u.make(fx.OFF, fx.on(CPU_GEMMA_CTX='12288'))
            for trial in ('gemma_exact', 'token_shadow'):
                with self.assertRaises(ValueError) as caught:
                    gate.check(trial, u.folders, pair)
                self.assertEqual(caught.exception.args[0], 'series')

    def test_other_new_looking_pairs_rejected(self):
        s = self.exact()
        for pair in ('562/561', '560/562', '559/562', '562/563'):
            with self.assertRaises(ValueError) as caught:
                gate.check('gemma_exact', s.folders, pair)
            self.assertIn(caught.exception.args[0], ('pair', 'version', 'series'))

    def test_versions_must_match_the_pair(self):
        s = self.candidate()
        s.edit(1, 'B', 'report.json', lambda r: r.update(version='0.8.561'))
        self.invalid('version', s, 'candidate')
        t = self.exact()
        t.edit(0, 'A', 'trial.json', lambda m: m.update(version='0.8.561'))
        self.invalid('version', t, 'gemma_exact')

    def test_at_least_three_pairs_in_order(self):
        s = self.exact(count=2)
        self.invalid('series', s, 'gemma_exact')
        t = self.candidate()
        (t.folders[2]/'order.txt').write_text('BA')
        self.invalid('order', t, 'candidate')


class TokenSetting(Base):
    def test_562_must_state_the_key(self):
        s = self.exact()
        s.edit(1, 'B', 'trial.json', lambda m: m['settings'].pop(TOKEN))
        self.invalid('settings', s, 'gemma_exact')
        t = self.candidate()
        t.edit(0, 'B', 'trial.json', lambda m: m['settings'].pop(TOKEN))
        self.invalid('settings', t, 'candidate')

    def test_bad_values(self):
        for value in ('Exact', 'on', '1', 'shadow ', 0, None):
            s = self.exact()
            s.edit(0, 'B', 'trial.json', lambda m: m['settings'].update({TOKEN: value}))
            self.invalid('settings', s, 'gemma_exact')

    def test_older_versions_lack_the_key(self):
        s = self.candidate()
        s.edit(1, 'A', 'trial.json', lambda m: m['settings'].update({TOKEN: '0'}))
        self.invalid('settings', s, 'candidate')
        for pair, b in (('561/561', fx.on(CPU_GEMMA_CTX='12288', VERIFY_INPUT='1')),
                        ('560/560', fx.on(CPU_GEMMA_CTX='12288'))):
            a = fx.on(VERIFY_INPUT='1') if pair == '561/561' else fx.OFF
            t = self.series(pair)
            t.make(a, b, metrics=(PLAIN, RAISED))
            self.assertTrue(t.check('gemma_ctx')['passed'], pair)
            t.edit(0, 'B', 'trial.json', lambda m: m['settings'].update({TOKEN: '0'}))
            self.invalid('settings', t, 'gemma_ctx')

    def test_exact_only_with_full_12288(self):
        for b in (s562('exact', VERIFY_INPUT='1'),
                  s562('exact', TRANSLATION_CONTEXT='8192', VERIFY_INPUT='1'),
                  s562('exact', FINAL_CONTEXT='8192', VERIFY_INPUT='1'),
                  s562('exact', BATCH='512', VERIFY_INPUT='1')):
            with self.assertRaises(ValueError):
                gate.validate_settings(b, gate.SETTINGS_562)
            s = self.series('562/562')
            s.make(s562(VERIFY_INPUT='1'), b, metrics=(PLAIN, metrics(RAISED, dict(count_exact=1))))
            self.invalid('settings', s, 'combined')
            t = self.candidate(b)
            self.invalid('settings', t, 'candidate')

    def test_exact_only_in_b(self):
        both = s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1')
        s = self.series('562/562')
        s.make(both, both)
        self.invalid('settings', s, 'gemma_exact')
        t = self.series('562/562')
        t.make(both, s562(VERIFY_INPUT='1'))
        self.invalid('settings', t, 'combined')

    def test_gemma_exact_changes_both_keys_and_nothing_else(self):
        s = self.series('562/562')
        s.make(s562(VERIFY_INPUT='1'), s562(CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'))
        self.invalid('settings', s, 'gemma_exact')  # 12288 alone is the gemma_ctx trial
        t = self.series('562/562')
        t.make(s562(VERIFY_INPUT='1'), s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'))
        self.invalid('settings', t, 'gemma_ctx')  # and exact is not part of gemma_ctx
        u = self.series('562/562')
        u.make(s562(VERIFY_INPUT='1'), s562('exact', CPU_GEMMA_CTX='12288', REUSE_NB='gap', VERIFY_INPUT='1'))
        self.invalid('settings', u, 'gemma_exact')
        v = self.series('562/562')
        v.make(s562(VERIFY_INPUT='1', LLM_SPEED='report'),
               s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1', LLM_SPEED='0'))
        self.invalid('settings', v, 'gemma_exact')

    def test_shadow_is_never_part_of_an_approval(self):
        shadow = s562('shadow', VERIFY_INPUT='1')
        for trial, a, b in (('combined', s562(), s562('shadow', REUSE_NB='gap')),
                            ('combined', s562(VERIFY_INPUT='1'), s562('shadow', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1')),
                            ('gemma_ctx', shadow, s562('shadow', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1')),
                            ('nb_gap', s562('shadow'), s562('shadow', REUSE_NB='gap')),
                            ('token_shadow', shadow, shadow)):
            s = self.series('562/562')
            s.make(a, b)
            self.invalid('settings', s, trial)
        t = self.candidate(s562('shadow', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'))
        self.invalid('settings', t, 'candidate')
        u = self.series('561/562')
        u.make(s561(), s562('shadow'))
        self.invalid('settings', u, 'baseline')


class Verification(Base):
    def test_text_trials_need_verify_on_both_sides(self):
        s = self.exact()
        self.assertTrue(s.check('gemma_exact')['passed'])
        for group in 'AB':  # one leg without verification is an unregistered difference
            t = self.exact()
            t.edit(1, group, 'trial.json', lambda m: m['settings'].update(SUBSYNQ_VERIFY_INPUT='0'))
            self.invalid('settings', t, 'gemma_exact')
        v = self.exact()
        for i in range(3):
            for group in 'AB':
                v.edit(i, group, 'trial.json', lambda m: m['settings'].update(SUBSYNQ_VERIFY_INPUT='0'))
        self.assertIn('settings', self.reasons(v, 'gemma_exact'))
        u = self.candidate()
        for i in range(3):
            u.edit(i, 'A', 'trial.json', lambda m: m['settings'].update(SUBSYNQ_VERIFY_INPUT='0'))
        self.assertIn('settings', self.reasons(u, 'candidate'))

    def test_speech_and_baseline_keep_verify_off(self):
        s = self.series('562/562')
        s.make(s562(VERIFY_INPUT='1'), s562(REUSE_NB='gap', VERIFY_INPUT='1'),
               metrics=Speech.NB, starts=(None, None))
        self.assertIn('settings', self.reasons(s, 'nb_gap'))
        t = self.series('561/562')
        t.make(s561(VERIFY_INPUT='1'), s562(VERIFY_INPUT='1'), scale=(10, 10), starts=(None, None))
        self.assertIn('settings', self.reasons(t, 'baseline'))

    def test_every_call_proven_on_both_sides(self):
        for group, change in (('A', dict(engine_measured=6)), ('A', dict(input_confirmed=6)),
                              ('A', dict(input_unknown=1)), ('B', dict(engine_unverified=1)),
                              ('B', dict(input_invalid=1)), ('B', dict(input_unsupported=1)),
                              ('B', dict(llm_truncated=1)), ('A', dict(llm_errors=1))):
            s = self.candidate()
            s.edit(2, group, 'report.json', lambda r: r['attempts'][0]['metrics'].update(change))
            self.assertIn('text_evidence', self.reasons(s, 'candidate'), (group, change))

    def test_full_inputs_and_answers_required(self):
        s = self.exact()
        s.edit(1, 'A', 'trial.json', lambda m: m.update(full_inputs_verified=False))
        self.assertIn('text_evidence', self.reasons(s, 'gemma_exact'))
        t = self.exact()
        t.edit(0, 'B', 'quality.json', lambda q: q.update(answer_sha256=[fx.SHA]*6))
        self.assertFalse(t.check('gemma_exact')['passed'])


class InputBudget(Base):
    def test_reference_without_full_headroom_never_approves(self):
        for group in 'AB':
            s = self.exact()
            s.edit(1, group, 'report.json', lambda r: r['attempts'][0]['metrics'].update(input_budget=2))
            reasons = self.reasons(s, 'gemma_exact')
            self.assertIn('input_budget', reasons, group)
            self.assertIn('text_evidence', reasons, group)
        t = self.candidate()
        t.edit(0, 'A', 'report.json', lambda r: r['attempts'][0]['metrics'].update(input_budget=1))
        self.assertIn('input_budget', self.reasons(t, 'candidate'))

    def test_context_budget_counts_as_well(self):
        s = self.exact()
        s.edit(2, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(ctx_budget=1))
        reasons = self.reasons(s, 'gemma_exact')
        self.assertIn('input_budget', reasons)
        self.assertIn('context', reasons)

    def test_also_outside_text_trials(self):
        s = self.series('562/562')
        s.make(s562(), s562(REUSE_NB='gap'), metrics=Speech.NB, starts=(None, None))
        self.assertTrue(s.check('nb_gap')['passed'])
        s.edit(0, 'A', 'report.json', lambda r: r['attempts'][0]['metrics'].update(input_budget=1))
        self.assertEqual(self.reasons(s, 'nb_gap'), ['input_budget'])

    def test_corrected_margin_reference_is_not_a_baseline(self):
        margin = s561(CPU_GEMMA_CTX='12288', VERIFY_INPUT='1')
        s = self.series('561/562')
        s.make(margin, s562(CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'), scale=(10, 10), metrics=(RAISED, RAISED))
        self.invalid('settings', s, 'baseline')
        t = self.series('561/562')
        t.make(margin, s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'), metrics=(RAISED, RAISED))
        self.invalid('settings', t, 'candidate')
        u = self.series('562/562')
        u.make(s562(CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'), s562('exact', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'))
        self.invalid('settings', u, 'gemma_exact')

    def test_earlier_pairs_keep_their_reasons(self):
        s = self.series('561/561')
        s.make(fx.on(VERIFY_INPUT='1'), fx.on(TRANSLATION_CONTEXT='8192', VERIFY_INPUT='1'),
               metrics=(PLAIN, metrics(RAISED, dict(input_budget=1))))
        reasons = self.reasons(s, 'translation_context')
        self.assertIn('text_evidence', reasons)
        self.assertNotIn('input_budget', reasons)
        self.assertNotIn('token_counts', s.check('translation_context')['results'])


class Counts(Base):
    def test_exact_passes_and_reports_counts(self):
        outcome = self.exact().check('gemma_exact')
        self.assertTrue(outcome['passed'], outcome)
        self.assertEqual(outcome['pair'], '562/562')
        zero = dict(count_exact=0, count_unknown=0, count_mismatch=0)
        self.assertEqual(outcome['results']['token_counts'],
                         dict(a=[zero]*3, b=[dict(count_exact=5, count_unknown=0, count_mismatch=0)]*3))
        self.assertEqual(outcome['results']['text_starts'], dict(a=[5]*3, b=[3]*3))
        self.assertNotIn(fx.SECRET, json.dumps(outcome))

    def test_exact_needs_successful_counts(self):
        for change in (dict(count_exact=0), dict(count_mismatch=1)):
            s = self.exact()
            s.edit(1, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(change))
            self.assertEqual(self.reasons(s, 'gemma_exact'), ['count'], change)
        t = self.exact(metrics=(PLAIN, RAISED))  # no counter at all
        self.assertEqual(self.reasons(t, 'gemma_exact'), ['count'])

    def test_unknown_counts_cannot_approve_activation(self):
        s = self.exact(metrics=(PLAIN, metrics(RAISED, dict(count_exact=1, count_unknown=30))))
        self.assertIn('count', self.reasons(s, 'gemma_exact'))

    def test_counts_without_the_setting_are_mislabelled(self):
        for name in gate.COUNTS:
            s = self.exact()
            s.edit(0, 'A', 'report.json', lambda r: r['attempts'][0]['metrics'].update({name: 1}))
            self.assertEqual(self.reasons(s, 'gemma_exact'), ['count'], name)
        t = self.candidate()
        t.edit(2, 'A', 'report.json', lambda r: r['attempts'][0]['metrics'].update(count_exact=1))
        self.assertIn('count', self.reasons(t, 'candidate'))

    def test_exact_still_needs_the_raised_context(self):
        s = self.exact(metrics=(PLAIN, metrics(RAISED, dict(count_exact=3, ctx_raised=0, ctx_confirmed=1, ctx_fits=1))))
        self.assertIn('context', self.reasons(s, 'gemma_exact'))
        t = self.exact()
        t.edit(0, 'B', 'engine.json', lambda e: e['starts'][1].update(ctx_effective=8000))
        self.assertIn('context', self.reasons(t, 'gemma_exact'))

    def test_gemma_ctx_without_counting_still_works(self):
        s = self.series('562/562')
        s.make(s562(VERIFY_INPUT='1'), s562(CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'), metrics=(PLAIN, RAISED))
        self.assertTrue(s.check('gemma_ctx')['passed'])


class Shadow(Base):
    def make(self, **kw):
        s = self.series('562/562')
        kw.setdefault('metrics', (PLAIN, metrics(PLAIN, dict(count_exact=7))))
        kw.setdefault('starts', (5, 5))
        s.make(s562(VERIFY_INPUT='1'), s562('shadow', VERIFY_INPUT='1'), **kw)
        return s

    def test_never_approves(self):
        outcome = self.make().check('token_shadow')
        self.assertFalse(outcome['passed'])
        self.assertEqual(outcome['reasons'], ['diagnostic'])
        self.assertEqual(outcome['results']['token_counts']['b'][0]['count_exact'], 7)
        self.assertIn('elapsed', outcome['results'])

    def test_counting_must_not_steer(self):
        self.assertEqual(self.reasons(self.make(starts=(5, 3)), 'token_shadow'), ['diagnostic', 'starts'])
        s = self.make(scale=(10, 12))  # slower B is shown, not judged
        self.assertEqual(self.reasons(s, 'token_shadow'), ['diagnostic'])

    def test_mismatches_and_missing_counts(self):
        s = self.make(metrics=(PLAIN, metrics(PLAIN, dict(count_exact=6, count_mismatch=1))))
        self.assertEqual(self.reasons(s, 'token_shadow'), ['count', 'diagnostic'])
        t = self.make(metrics=(PLAIN, PLAIN))
        self.assertEqual(self.reasons(t, 'token_shadow'), ['count', 'diagnostic'])

    def test_partial_shadow_count_is_incomplete(self):
        s = self.make(metrics=(PLAIN, metrics(PLAIN, dict(count_exact=6))))
        self.assertIn('count', self.reasons(s, 'token_shadow'))

    def test_quality_and_evidence_still_checked(self):
        s = self.make()
        with (s.folders[1]/'B'/'output.srt').open('ab') as stream:
            stream.write(b'x')
        self.assertIn('quality', self.reasons(s, 'token_shadow'))
        t = self.make(starts=(5, None))
        self.assertIn('text_evidence', self.reasons(t, 'token_shadow'))


class Batch(Base):
    def test_equal_fixed_batch_in_both_legs(self):
        for value in ('512', '1024'):
            s = self.series('562/562')
            s.make(s562(BATCH=value, VERIFY_INPUT='1'),
                   s562('exact', BATCH=value, CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'),
                   batch=int(value), metrics=(PLAIN, metrics(RAISED, dict(count_exact=2))))
            self.assertTrue(s.check('gemma_exact')['passed'], value)
            s.edit(1, 'A', 'engine.json', lambda e: e['starts'][2].update(batch=256, ubatch=256))
            self.assertIn('batch', self.reasons(s, 'gemma_exact'))
        t = self.series('562/562')
        t.make(s562(BATCH='512', VERIFY_INPUT='1'), s562(BATCH='1024', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1'),
               metrics=(PLAIN, RAISED))
        self.invalid('settings', t, 'gemma_ctx')

    def test_batch_alone_is_a_text_trial_in_combined(self):
        s = self.series('562/562')
        s.make(s562(VERIFY_INPUT='1'), s562(BATCH='512', VERIFY_INPUT='1'), batch=512, metrics=(PLAIN, PLAIN))
        self.assertTrue(s.check('combined')['passed'])
        s.edit(2, 'B', 'engine.json', lambda e: e['starts'][2].update(batch=1024, ubatch=1024))
        self.assertEqual(self.reasons(s, 'combined'), ['batch'])
        t = self.series('562/562')
        t.make(s562(VERIFY_INPUT='1'), s562(BATCH='512'), batch=512, metrics=(PLAIN, {}))
        self.assertIn('settings', self.reasons(t, 'combined'))  # a fixed batch changes requests: verify

    def test_automatic_batch_evidence(self):
        s = self.exact()
        self.assertEqual(s.check('gemma_exact')['results']['engine_shapes']['b'][0][0][1:], [1024, 1024])
        s.edit(1, 'A', 'engine.json', lambda e: e['starts'][0].update(ubatch=256))
        self.assertIn('batch', self.reasons(s, 'gemma_exact'))

    def test_isolated_context_cannot_claim_a_batch_effect(self):
        s = self.exact()
        s.edit(1, 'A', 'engine.json', lambda e: e['starts'][0].update(batch=512, ubatch=512))
        self.assertIn('batch', self.reasons(s, 'gemma_exact'))

    def test_untouched_561_keeps_automatic_batch(self):
        b = s562('exact', BATCH='1024', CPU_GEMMA_CTX='12288', VERIFY_INPUT='1')
        s = self.candidate(b, batch=1024)
        for i in range(3):
            s.edit(i, 'A', 'engine.json', lambda e: [x.update(batch=512, ubatch=512) for x in e['starts']])
        self.assertTrue(s.check('candidate')['passed'])
        s.edit(1, 'B', 'engine.json', lambda e: e['starts'][0].update(batch=512, ubatch=512))
        self.assertIn('batch', self.reasons(s, 'candidate'))
        t = self.series('561/562')
        t.make(s561(BATCH='512', VERIFY_INPUT='1'), b, batch=512, metrics=(PLAIN, metrics(RAISED, dict(count_exact=1))))
        self.invalid('settings', t, 'candidate')


class Activation(Base):
    def test_candidate_passes(self):
        outcome = self.candidate().check('candidate')
        self.assertTrue(outcome['passed'], outcome)
        self.assertEqual(outcome['pair'], '561/562')

    def test_combined_562(self):
        s = self.series('562/562')
        s.make(s562(VERIFY_INPUT='1'), s562('exact', CPU_GEMMA_CTX='12288', REUSE_NB='gap', VERIFY_INPUT='1'),
               metrics=(metrics(PLAIN, Speech.NB[0]), metrics(RAISED, Speech.NB[1], dict(count_exact=3))))
        self.assertTrue(s.check('combined')['passed'])
        s.edit(1, 'B', 'report.json', lambda r: (r['attempts'][0]['metrics'].update(srt_ms=900),
                                                 r['attempts'][0].update(elapsed_ms=950)))
        self.assertIn('srt', self.reasons(s, 'combined'))

    def test_time_requirements(self):
        s = self.candidate()
        for i in range(3):
            s.edit(i, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(srt_ms=320+470))
        self.assertIn('text_time', self.reasons(s, 'candidate'))  # 6 % is not 10 %
        t = self.candidate()
        t.edit(2, 'B', 'report.json', lambda r: r['attempts'][0].update(elapsed_ms=1000))
        self.assertIn('elapsed', self.reasons(t, 'candidate'))
        u = self.candidate()
        u.edit(1, 'B', 'report.json', lambda r: (r['attempts'][0]['metrics'].update(srt_ms=900),
                                                 r['attempts'][0].update(elapsed_ms=950)))
        reasons = self.reasons(u, 'candidate')
        self.assertIn('srt', reasons)
        self.assertIn('text_time', reasons)

    def test_starts(self):
        self.assertIn('starts', self.reasons(self.candidate(starts=(5, 4)), 'candidate'))  # reference cap 3
        self.assertTrue(self.candidate(starts=(5, 4), reference=False).check('candidate')['passed'])
        self.assertIn('starts', self.reasons(self.candidate(starts=(3, 4), reference=False), 'candidate'))
        s = self.exact()
        s.edit(1, 'B', 'engine.json', lambda e: e['starts'][1].update(status='unknown'))
        self.assertIn('unknown_start', self.reasons(s, 'gemma_exact'))
        t = self.exact(starts=(5, None))
        self.assertIn('text_evidence', self.reasons(t, 'gemma_exact'))

    def test_quality_byte_for_byte(self):
        s = self.exact()
        s.edit(2, 'B', 'quality.json', lambda q: q['decisions'].append('x'))
        outcome = s.check('gemma_exact')
        self.assertIn('quality', outcome['reasons'])
        self.assertNotIn(fx.SECRET, json.dumps(outcome))

    def test_observation_and_cleanup_still_required(self):
        for name, change, code in (
                ('watch.json', lambda w: w.update(schema=559), 'observation'),
                ('watch.json', lambda w: w['owners']['engine']['cgroup']['delta'].update(events_oom_kill=1), 'observation'),
                ('trial.json', lambda m: m.update(restarted=True), 'coverage'),
                ('engine.json', lambda e: e['cleanup'].update(active_models_after=1), 'cleanup'),
                ('engine.json', lambda e: e['coverage'].update(gaps=1), 'engine_coverage'),
                ('report.json', lambda r: r['attempts'][0]['metrics'].update(metrics_dropped=1), 'cleanup')):
            s = self.exact()
            s.edit(1, 'B', name, change)
            self.invalid(code, s, 'gemma_exact')

    def test_same_model_revision(self):
        s = self.candidate()
        s.edit(0, 'B', 'engine.json', lambda e: e.update(revision='fedcba9876543210'))
        self.invalid('unmatched', s, 'candidate')


class Speech(Base):
    NB = ({'nb_whisper_loads': 7}, {'nb_whisper_loads': 5, 'nb_reuse_gap_done': 2, 'nb_reuse_retry_done': 1})
    HIT = ({'large_v3_loads': 2, 'map_hits': 1}, {'large_v3_loads': 1, 'map_hits': 1, 'deferred_primary': 1})
    MISS = ({'large_v3_loads': 2}, {'large_v3_loads': 2, 'deferred_primary': 1})

    def make(self, b, values, pair='562/562', **kw):
        s = self.series(pair)
        s.make(s561() if pair == '561/562' else s562(), b, metrics=values, starts=(None, None), **kw)
        return s

    def test_nb(self):
        for trial, value in (('nb_gap', 'gap'), ('nb_retry', 'retry'), ('nb_both', 'both')):
            self.assertTrue(self.make(s562(REUSE_NB=value), self.NB).check(trial)['passed'], trial)
        s = self.make(s562(REUSE_NB='gap'), ({'nb_whisper_loads': 7}, {'nb_whisper_loads': 5}))
        self.assertEqual(self.reasons(s, 'nb_gap'), ['unconfirmed_reuse'])
        t = self.make(s562(REUSE_NB='gap'), ({'nb_whisper_loads': 5}, self.NB[1]))
        self.assertEqual(self.reasons(t, 'nb_gap'), ['starts'])
        u = self.make(s562(REUSE_NB='gap'), self.NB)
        u.edit(1, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(raw_ms=400))
        self.assertIn('raw', self.reasons(u, 'nb_gap'))
        v = self.make(s562(REUSE_NB='gap'), self.NB)
        v.edit(2, 'B', 'watch.json', lambda w: w['owners']['worker']['cgroup'].update(reserve_bytes=0))
        self.invalid('observation', v, 'nb_gap')
        w = self.make(s562(REUSE_NB='gap'), self.NB, pair='561/562')
        self.assertTrue(w.check('candidate')['passed'])  # speech-only candidate: no engine evidence

    def test_defer_hit(self):
        self.assertTrue(self.make(s562(DEFER_PRIMARY='1'), self.HIT).check('defer_hit')['passed'])
        s = self.make(s562(DEFER_PRIMARY='1'), (self.HIT[0], dict(self.HIT[1], large_v3_loads=2)))
        self.assertEqual(self.reasons(s, 'defer_hit'), ['starts'])
        t = self.make(s562(DEFER_PRIMARY='1'), ({'map_hits': 1}, self.HIT[1]))
        self.assertEqual(self.reasons(t, 'defer_hit'), ['starts'])  # missing counter, no crash
        u = self.make(s562(DEFER_PRIMARY='1'), (self.HIT[0], dict(self.HIT[1], deferred_primary=0)))
        self.assertEqual(self.reasons(u, 'defer_hit'), ['map'])
        v = self.make(s562(DEFER_PRIMARY='1'), self.HIT)
        v.edit(0, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(raw_ms=400))
        self.assertIn('raw', self.reasons(v, 'defer_hit'))

    def test_defer_miss_no_extra_start(self):
        self.assertTrue(self.make(s562(DEFER_PRIMARY='1'), self.MISS).check('defer_miss')['passed'])
        s = self.make(s562(DEFER_PRIMARY='1'), (self.MISS[0], dict(self.MISS[1], large_v3_loads=3)))
        self.assertEqual(self.reasons(s, 'defer_miss'), ['starts'])
        t = self.make(s562(DEFER_PRIMARY='1'), (dict(self.MISS[0], ml_whisper_starts=2),
                                                dict(self.MISS[1], ml_whisper_starts=3)))
        self.assertEqual(self.reasons(t, 'defer_miss'), ['starts'])
        u = self.make(s562(DEFER_PRIMARY='1'), (self.MISS[0], dict(self.MISS[1], nb_whisper_loads=1)))
        self.assertEqual(self.reasons(u, 'defer_miss'), ['starts'])
        v = self.make(s562(DEFER_PRIMARY='1'), ({}, {'deferred_primary': 1}))
        self.assertEqual(self.reasons(v, 'defer_miss'), ['starts'])

    def test_defer_miss_no_time_regression_and_no_map_hit(self):
        s = self.make(s562(DEFER_PRIMARY='1'), self.MISS)
        s.edit(1, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(raw_ms=401))
        self.assertEqual(self.reasons(s, 'defer_miss'), ['regression'])
        t = self.make(s562(DEFER_PRIMARY='1'), self.MISS)
        t.edit(0, 'B', 'report.json', lambda r: r['attempts'][0].update(elapsed_ms=1001))
        self.assertEqual(self.reasons(t, 'defer_miss'), ['regression'])
        u = self.make(s562(DEFER_PRIMARY='1'), self.HIT)
        self.assertIn('map', self.reasons(u, 'defer_miss'))

    def test_defer_needs_the_flag_only_in_b(self):
        s = self.series('562/562')
        s.make(s562(DEFER_PRIMARY='1'), s562(DEFER_PRIMARY='1'), metrics=self.HIT, starts=(None, None))
        self.invalid('settings', s, 'defer_hit')

    def test_earlier_pairs_unchanged(self):

        s = self.series('561/561')
        s.make(fx.OFF, fx.on(DEFER_PRIMARY='1'), metrics=(self.MISS[0], dict(self.MISS[1], large_v3_loads=3)),
               starts=(None, None))
        self.assertTrue(s.check('defer_miss')['passed'])
        t = self.series('559/560')
        t.make(fx.OFF, fx.OFF, scale=(10, 10), starts=(None, None),
               metrics=({}, {'large_v3_loads': 1}))
        t.edit(0, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(raw_ms=401))
        self.assertTrue(t.check('baseline')['passed'])


class Baseline(Base):
    def make(self, **kw):
        s = self.series('561/562')
        kw.setdefault('scale', (10, 10))
        kw.setdefault('starts', (None, None))
        s.make(s561(), s562(), **kw)
        return s

    def test_no_regression_passes(self):
        outcome = self.make(metrics=(dict(large_v3_loads=2, ml_gemma_starts=5),
                                     dict(large_v3_loads=2, ml_gemma_starts=5))).check('baseline')
        self.assertTrue(outcome['passed'], outcome)
        self.assertEqual(outcome['results']['elapsed']['deltas_ms'], [0, 0, 0])

    def test_any_slower_milestone_is_a_regression(self):
        for change in (lambda a: a['metrics'].update(raw_ms=401),
                       lambda a: a['metrics'].update(srt_ms=901),
                       lambda a: a.update(elapsed_ms=1001)):
            s = self.make()
            s.edit(2, 'B', 'report.json', lambda r: change(r['attempts'][0]))
            self.assertEqual(self.reasons(s, 'baseline'), ['regression'])

    def test_no_extra_start_of_any_model(self):
        for values in (({'large_v3_loads': 2}, {'large_v3_loads': 3}),
                       ({}, {'nb_whisper_loads': 1}),
                       ({'ml_gemma_starts': 5}, {'ml_gemma_starts': 6}),
                       ({'svc_qwen_asr_loads': 1}, {'svc_qwen_asr_loads': 2})):
            self.assertEqual(self.reasons(self.make(metrics=values), 'baseline'), ['starts'], values)
        self.assertTrue(self.make(metrics=({'large_v3_loads': 2}, {'large_v3_loads': 1})).check('baseline')['passed'])

    def test_quality_and_settings(self):
        s = self.make()
        s.edit(1, 'B', 'quality.json', lambda q: q['words'].append('x'))
        self.assertEqual(self.reasons(s, 'baseline'), ['quality'])
        for b in (s562(REUSE_NB='gap'), s562(BATCH='512'), s562(LLM_SPEED='report')):
            t = self.series('561/562')
            t.make(s561(), b, scale=(10, 10), starts=(None, None))
            self.invalid('settings', t, 'baseline')


class Release561(Base):

    def test_561_pairs(self):
        for pair in ('559/561', '560/561'):
            s = self.series(pair)
            s.make(fx.OFF, fx.OFF)
            self.assertTrue(s.check('baseline')['passed'], pair)

    def test_older_reports_and_missing_evidence_option(self):
        s = self.series('559/560')
        s.make(fx.OFF, fx.OFF)
        for i in range(3):
            for side in 'AB':
                s.edit(i, side, 'trial.json', lambda d: d['settings'].pop('SUBSYNQ_VERIFY_INPUT'))
        self.assertTrue(s.check('baseline')['passed'])
        t = self.series('561/561')
        t.make(fx.OFF, fx.on(TRANSLATION_CONTEXT='8192'))
        self.assertIn('settings', t.check('translation_context')['reasons'])

    def test_requires_per_call_evidence(self):
        s = self.series('561/561')
        s.make(fx.on(VERIFY_INPUT='1'), fx.on(TRANSLATION_CONTEXT='8192', VERIFY_INPUT='1'), metrics=(PLAIN, RAISED))
        self.assertTrue(s.check('translation_context')['passed'])
        for key, value in (('engine_measured', 6), ('input_unknown', 1), ('input_confirmed', 5),
                           ('engine_unverified', 1), ('metrics_dropped', 1)):
            t = self.series('561/561')
            t.make(fx.on(VERIFY_INPUT='1'), fx.on(TRANSLATION_CONTEXT='8192', VERIFY_INPUT='1'),
                   metrics=(PLAIN, {**RAISED, key: value}))
            if key == 'metrics_dropped':
                self.invalid('cleanup', t, 'translation_context')
            else:
                self.assertIn('text_evidence', t.check('translation_context')['reasons'])


class CommandLine(Base):
    def run_tool(self, *args):
        process = subprocess.run([sys.executable, '-B', str(ROOT/'tools'/'model_load_check.py'), *map(str, args)],
                                 capture_output=True, text=True, timeout=60)
        return process.returncode, json.loads(process.stdout)

    def test_new_pairs(self):
        s = self.exact()
        code, answer = self.run_tool('--pair', '562/562', 'gemma_exact', *s.folders)
        self.assertEqual((code, answer['passed'], answer['pair']), (0, True, '562/562'))
        self.assertNotIn(fx.SECRET, json.dumps(answer))
        t = self.candidate()
        code, answer = self.run_tool('--pair', '561/562', 'candidate', *t.folders)
        self.assertEqual((code, answer['passed']), (0, True))
        t.edit(0, 'A', 'trial.json', lambda m: m['settings'].update({TOKEN: '0'}))
        self.assertEqual(self.run_tool('--pair', '561/562', 'candidate', *t.folders),
                         (1, dict(passed=False, reasons=['invalid_input', 'settings'])))
        code, answer = self.run_tool('--pair', '562/561', 'gemma_exact', *s.folders)
        self.assertEqual((code, answer), (1, dict(passed=False, reasons=['invalid_input', 'pair'])))

    def test_shadow_exits_with_failure(self):
        u = self.series('562/562')
        u.make(s562(VERIFY_INPUT='1'), s562('shadow', VERIFY_INPUT='1'), starts=(5, 5),
               metrics=(PLAIN, metrics(PLAIN, dict(count_exact=7))))
        code, answer = self.run_tool('--pair', '562/562', 'token_shadow', *u.folders)
        self.assertEqual((code, answer['passed'], answer['reasons']), (1, False, ['diagnostic']))


if __name__ == '__main__':
    unittest.main()
