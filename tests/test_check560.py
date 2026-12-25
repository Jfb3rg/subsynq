import contextlib
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'app')]
import model_load_check as gate

G = 1024**3
OFF = {key: values[0] for key, values in gate.SETTINGS.items()}
SHA = 'ab'*32
SECRET = 'private-title-words'


def on(**changes):
    settings = dict(OFF)
    settings.update({'SUBSYNQ_'+key: value for key, value in changes.items()})
    return settings


def report(version, job, k, metrics, device='cpu'):
    attempt = dict(number=1, device=device, started_at='2026-12-18T10:00:00+00:00',
                   updated_at='2026-12-18T10:30:00+00:00', outcome='completed', phase='cleanup',
                   elapsed_ms=100*k, queue_ms=7, cleanup='confirmed',
                   metrics=dict(dict(raw_ms=40*k, srt_ms=90*k, llm_stops=7), **metrics),
                   phases={}, memory={}, peaks={}, dropped=0, events=[])
    return dict(schema=2, job_id=job, instance='standard', version=version, attempts=[attempt])


def engine(version, job, count, batch=1024, device='cpu'):
    starts = [dict(seq=i, at_ms=1000*i, generation=i, instance=f'gen{i}', status='verified',
                   reason='cold' if i == 1 else 'context', ctx_requested=8192, ctx_effective=8192,
                   batch=batch, ubatch=batch) for i in range(1, count+1)]
    return dict(schema=1, engine='exclusive', version=version, job_id=job, attempt=1, device=device,
                model='gemma4:12b', revision='0123456789abcdef', starts=starts,
                coverage=dict(started_before_first_load=True, ended_after_cleanup=True, complete=True,
                              gaps=0, end_ms=1_000_000),
                cleanup=dict(confirmed=True, active_models_after=0, at_ms=900_000))


class Series:

    def __init__(self, root, pair):
        self.root, self.pair, self.job = root, pair, 100
        self.versions = gate.PAIRS[pair]

    def make(self, a_settings=None, b_settings=None, *, count=3, scale=(10, 8), metrics=({}, {}),
             starts=(5, 3), batch=1024, reference=True, meta=({}, {}), with_engine=True,
             owners=('worker', 'engine', 'service', 'web'), legacy=False):
        self.folders = []
        for i in range(count):
            folder = self.root/f'{self.pair.replace("/", "-")}-{i}'
            folder.mkdir()
            (folder/'order.txt').write_text('BA' if i % 2 else 'AB')
            for index, group in enumerate('AB'):
                side = folder/group
                side.mkdir()
                version = self.versions[index]
                self.job += 1
                trial = dict.fromkeys(gate.MATCH, 'fixed')
                trial.update(device='cpu', cache='warm', track=0, automatic_quality=True, memory_ok=True,
                             restarted=False, active_after=False, observed_ms=45000,
                             batch_verified=True, slowdown_verified=True, false_releases=0, full_inputs_verified=True)
                if not legacy:
                    trial.update(version=version, settings=dict((a_settings, b_settings)[index]),
                                 other_settings_sha256=SHA, reference_sequence=reference)
                trial.update(meta[index])
                self.write(side/'trial.json', trial)
                self.write(side/'watch.json', dict(
                    schema=560, reasons=[], attention=[], trial_ms=5000, max_gap_ms=1000, max_skew_ms=5,
                    complete=True, observed_ms=45000, samples=51, min_available_bytes=G,
                    owners={role: dict(initial_children=1, final_children=0, final_rss_sum_bytes=G,
                                       cgroup=dict(generation_stable=True, limit_bytes=8*G, min_margin_bytes=G, reserve_bytes=G,
                                                   delta=dict(events_oom=0, events_oom_kill=0)))
                            for role in owners}))
                self.write(side/'quality.json', dict(dict.fromkeys(gate.QUALITY, [SECRET]), answer_sha256=[SHA]*7))
                (side/'output.srt').write_bytes(b'1\n00:00:00,000 --> 00:00:01,000\nTest\n')
                values = dict(metrics[index])
                if not legacy and any(trial['settings'].get(k, '0') != '0' for k in gate.CONTEXTS):
                    values.setdefault('ctx_raised', 1)
                    values.setdefault('ctx_confirmed', 1)
                self.write(side/'report.json', report(version, self.job, scale[index], values))
                if with_engine and starts[index] is not None:
                    self.write(side/'engine.json', engine(version, self.job, starts[index], batch))
            self.folders.append(folder)
        return self.folders

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data))

    def edit(self, index, group, name, change):
        path = self.folders[index]/group/name
        data = json.loads(path.read_text())
        change(data)
        self.write(path, data)

    def check(self, trial):
        return gate.check(trial, self.folders, self.pair)


class Base(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))

    def series(self, pair):
        folder = self.root/f'series{len(list(self.root.iterdir()))}'
        folder.mkdir()
        return Series(folder, pair)

    def invalid(self, code, series, trial):
        with self.assertRaises(ValueError) as caught:
            series.check(trial)
        self.assertEqual(caught.exception.args[0], code)


class Legacy559(Base):
    def test_default_pair_is_unchanged_558_559(self):
        s = self.series('558/559')
        s.make(legacy=True, metrics=({}, {'ml_gemma_starts': 3}))
        self.assertTrue(gate.check('combined', s.folders)['passed'])
        self.assertTrue(gate.check('combined', s.folders, '558/559')['passed'])
        self.assertTrue(gate.check('text', s.folders)['passed'])
        self.assertNotIn('pair', gate.check('combined', s.folders))

    def test_559_text_still_needs_report_counter_and_ignores_engine_file(self):
        s = self.series('558/559')
        s.make(legacy=True, starts=(5, 2))  # engine.json present, report lacks ml_gemma_starts
        self.assertIn('text_evidence', gate.check('text', s.folders)['reasons'])
        s.edit(0, 'B', 'engine.json', lambda e: e.update(schema=99))
        self.assertIn('text_evidence', gate.check('text', s.folders)['reasons'])

    def test_559_rejects_560_versions_and_new_trials(self):
        s = self.series('559/560')
        s.make(OFF, OFF)
        self.assertRaises(ValueError, gate.check, 'combined', s.folders)
        self.assertRaises(ValueError, gate.check, 'baseline', s.folders)

    def test_load_signature_kept(self):
        s = self.series('558/559')
        s.make(legacy=True)
        self.assertEqual(len(gate.load(s.folders[0]/'A')), 5)
        self.assertEqual(gate.load(s.folders[0]/'A')[-1], '0.8.558')


class Pairs(Base):
    def test_other_pairs_rejected(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        for pair in ('558/560', '560/559', '559/559', '561/560', '', None, '560-560'):
            with self.assertRaises(ValueError) as caught:
                gate.check('translation_context', s.folders, pair)
            self.assertIn(caught.exception.args[0], ('pair', 'series'))
        with self.assertRaises(ValueError) as caught:
            gate.check560('558/559', 'combined', s.folders)
        self.assertEqual(caught.exception.args[0], 'pair')

    def test_trials_belong_to_their_pair(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        for trial in ('text', 'meter', 'nb', 'qwen', 'baseline', 'candidate', 'unknown'):
            self.invalid('series', s, trial)
        t = self.series('559/560')
        t.make(OFF, OFF)
        for trial in ('combined', 'translation_context', 'text', 'meter'):
            self.invalid('series', t, trial)

    def test_at_least_three_pairs_and_order(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'), count=2)
        self.invalid('series', s, 'translation_context')
        u = self.series('560/560')
        u.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        (u.folders[1]/'order.txt').write_text('AB')
        self.invalid('order', u, 'translation_context')

    def test_mixed_versions(self):
        s = self.series('559/560')
        s.make(OFF, OFF)
        self.assertTrue(s.check('baseline')['passed'])
        s.edit(1, 'A', 'report.json', lambda r: r.update(version='0.8.558'))
        self.invalid('version', s, 'baseline')
        t = self.series('559/560')
        t.make(OFF, OFF)
        t.edit(2, 'B', 'trial.json', lambda m: m.update(version='0.8.559'))  # metadata of another run
        self.invalid('version', t, 'baseline')
        u = self.series('560/560')
        u.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        u.edit(0, 'A', 'report.json', lambda r: r.update(version='0.8.559'))
        u.edit(0, 'A', 'trial.json', lambda m: m.update(version='0.8.559'))
        self.invalid('version', u, 'translation_context')
        v = self.series('560/560')
        v.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        v.edit(0, 'A', 'trial.json', lambda m: m.pop('version'))
        self.invalid('version', v, 'translation_context')


class Settings(Base):
    def test_unknown_missing_or_bad_values(self):
        for change in (lambda m: m['settings'].update(SUBSYNQ_NEW_THING='1'),
                       lambda m: m['settings'].pop('SUBSYNQ_BATCH'),
                       lambda m: m['settings'].update(SUBSYNQ_BATCH='auto'),
                       lambda m: m['settings'].update(SUBSYNQ_LLM_SPEED='Apply'),
                       lambda m: m['settings'].update(SUBSYNQ_CPU_GEMMA_CTX=12288),
                       lambda m: m['settings'].update(SUBSYNQ_TRANSLATION_CONTEXT='4096'),
                       lambda m: m.update(settings=None),
                       lambda m: m.pop('settings'),
                       lambda m: m.update(other_settings_sha256='xyz'),
                       lambda m: m.update(other_settings_sha256=SHA.upper()),
                       lambda m: m.update(reference_sequence=1)):
            s = self.series('560/560')
            s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
            s.edit(1, 'B', 'trial.json', change)
            self.invalid('settings', s, 'translation_context')

    def test_context_trials_are_mutually_exclusive(self):
        both = on(TRANSLATION_CONTEXT='8192', CPU_GEMMA_CTX='12288')
        with self.assertRaises(ValueError):
            gate.validate_settings(both)
        s = self.series('559/560')
        s.make(OFF, both)
        self.invalid('settings', s, 'candidate')
        t = self.series('560/560')
        t.make(OFF, on(FINAL_CONTEXT='8192', TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', t, 'combined')

    def test_559_side_cannot_have_560_flag_or_any_variant(self):
        s = self.series('559/560')
        s.make(on(TRANSLATION_CONTEXT='8192'), on(TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', s, 'baseline')
        t = self.series('559/560')
        t.make(on(BATCH='512'), on(BATCH='512', TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', t, 'candidate')

    def test_only_registered_difference_in_560_560(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192', REUSE_NB='gap'))
        self.invalid('settings', s, 'translation_context')
        t = self.series('560/560')
        t.make(on(TRANSLATION_CONTEXT='8192'), on(TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', t, 'translation_context')
        u = self.series('560/560')
        u.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', u, 'gemma_ctx')  # wrong trial name for this difference
        v = self.series('560/560')
        v.make(on(LLM_SPEED='report'), on(LLM_SPEED='0', TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', v, 'translation_context')

    def test_both_sides_with_other_variant_on_rejected(self):
        s = self.series('560/560')
        s.make(on(REUSE_PARAKEET='1'), on(REUSE_PARAKEET='1', TRANSLATION_CONTEXT='8192'))
        self.invalid('settings', s, 'translation_context')

    def test_fixed_equal_batch_allowed_for_text_but_not_for_speech(self):
        s = self.series('560/560')
        s.make(on(BATCH='512'), on(BATCH='512', TRANSLATION_CONTEXT='8192'), batch=512)
        self.assertTrue(s.check('translation_context')['passed'])
        t = self.series('560/560')
        t.make(on(BATCH='512'), on(BATCH='512', REUSE_NB='gap'),
               metrics=({'nb_whisper_loads': 7}, {'nb_whisper_loads': 5, 'nb_reuse_gap_done': 2}))
        self.invalid('settings', t, 'nb_gap')

    def test_baseline_must_be_identical_and_candidate_must_change(self):
        s = self.series('559/560')
        s.make(OFF, on(LLM_SPEED='report'))
        self.invalid('settings', s, 'baseline')
        t = self.series('559/560')
        t.make(OFF, OFF)
        self.invalid('settings', t, 'candidate')
        u = self.series('559/560')
        u.make(OFF, on(LLM_SPEED='report'))
        self.invalid('settings', u, 'candidate')  # off-to-off difference is not a candidate

    def test_other_settings_must_match_inside_pair(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        s.edit(0, 'B', 'trial.json', lambda m: m.update(other_settings_sha256='cd'*32))
        self.invalid('unmatched', s, 'translation_context')
        t = self.series('560/560')
        t.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        t.edit(0, 'B', 'trial.json', lambda m: m.update(reference_sequence=False))
        self.invalid('unmatched', t, 'translation_context')
        u = self.series('560/560')
        u.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        u.edit(0, 'B', 'trial.json', lambda m: m.update(threads='other'))
        self.invalid('unmatched', u, 'translation_context')

    def test_series_cannot_mix_settings_or_reuse_jobs(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        s.edit(2, 'A', 'trial.json', lambda m: m['settings'].update(SUBSYNQ_LLM_SPEED='report'))
        s.edit(2, 'B', 'trial.json', lambda m: m['settings'].update(SUBSYNQ_LLM_SPEED='report'))
        self.invalid('mixed_series', s, 'translation_context')
        t = self.series('560/560')
        t.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        for name in ('report.json', 'engine.json'):
            t.edit(2, 'A', name, lambda r: r.update(job_id=101))
        self.invalid('mixed_series', t, 'translation_context')
        u = self.series('560/560')
        u.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        u.edit(1, 'A', 'trial.json', lambda m: m.update(cache='cold'))
        u.edit(1, 'B', 'trial.json', lambda m: m.update(cache='cold'))
        self.invalid('mixed_series', u, 'translation_context')


class EngineEvidence(Base):
    def text(self, **kw):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'), **kw)
        return s

    def test_missing_proof_cannot_authorise_trial(self):
        for key in ('schema', 'trial_ms', 'max_gap_ms', 'max_skew_ms'):
            s = self.text()
            s.edit(1, 'A', 'watch.json', lambda w: w.pop(key))
            self.invalid('observation', s, 'translation_context')
        for field in ('ctx_budget','ctx_invalid','llm_truncated','ctx_unknown','ctx_fits'):
            s = self.text()
            s.edit(2, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update({field: 1}))
            self.assertFalse(s.check('translation_context')['passed'])
        s = self.text()
        s.edit(1, 'B', 'trial.json', lambda m: m.pop('full_inputs_verified'))
        self.assertFalse(s.check('translation_context')['passed'])
        s = self.text()
        s.edit(1, 'B', 'quality.json', lambda q: q['answer_sha256'].clear())
        self.assertFalse(s.check('translation_context')['passed'])

    def test_verified_starts_pass_and_are_reported(self):
        s = self.text()
        outcome = s.check('translation_context')
        self.assertTrue(outcome['passed'], outcome)
        self.assertEqual(outcome['pair'], '560/560')
        self.assertEqual(outcome['results']['text_starts'], dict(a=[5]*3, b=[3]*3))
        self.assertEqual(outcome['results']['queue']['deltas_ms'], [0, 0, 0])
        self.assertNotIn(SECRET, json.dumps(outcome))

    def test_reference_cap_and_no_more_starts_than_a(self):
        s = self.text(starts=(5, 4))
        self.assertIn('starts', s.check('translation_context')['reasons'])
        t = self.text(starts=(5, 4), reference=False)
        self.assertTrue(t.check('translation_context')['passed'])  # no global cap for other media
        u = self.text(starts=(3, 4), reference=False)
        self.assertIn('starts', u.check('translation_context')['reasons'])
        v = self.text(starts=(3, 0))
        self.assertIn('starts', v.check('translation_context')['reasons'])

    def test_unknown_start_never_counts(self):
        s = self.text()
        s.edit(1, 'B', 'engine.json', lambda e: e['starts'][1].update(status='unknown', reason='unknown'))
        self.assertEqual(s.check('translation_context')['reasons'], ['unknown_start'])
        t = self.text()
        t.edit(0, 'A', 'engine.json', lambda e: e['starts'][0].update(status='unknown'))
        self.assertIn('unknown_start', t.check('translation_context')['reasons'])

    def test_missing_evidence(self):
        s = self.text(starts=(5, None))
        self.assertIn('text_evidence', s.check('translation_context')['reasons'])
        t = self.text(starts=(None, 3))
        self.assertIn('text_evidence', t.check('translation_context')['reasons'])
        u = self.text(owners=('worker', 'service'))
        self.assertIn('text_evidence', u.check('translation_context')['reasons'])
        v = self.text(with_engine=False)
        self.assertFalse(v.check('translation_context')['passed'])
        self.assertIn('text_starts', v.check('translation_context')['results'])

    def test_report_counter_alone_is_not_enough(self):
        s = self.text(starts=(None, None), metrics=({'ml_gemma_starts': 5}, {'ml_gemma_starts': 3}))
        self.assertIn('text_evidence', s.check('translation_context')['reasons'])

    def test_report_counter_must_agree(self):
        s = self.text(metrics=({'ml_gemma_starts': 5}, {'ml_gemma_starts': 3}))
        self.assertTrue(s.check('translation_context')['passed'])
        t = self.text(metrics=({'ml_gemma_starts': 5}, {'ml_gemma_starts': 2}))
        self.invalid('engine_conflict', t, 'translation_context')

    def test_coverage_gaps(self):
        for change in (lambda e: e['coverage'].update(complete=False),
                       lambda e: e['coverage'].update(gaps=1),
                       lambda e: e['coverage'].update(started_before_first_load=False),
                       lambda e: e['coverage'].update(ended_after_cleanup=False),
                       lambda e: e['coverage'].update(end_ms=800_000),
                       lambda e: e['starts'][-1].update(at_ms=950_000)):
            s = self.text()
            s.edit(2, 'B', 'engine.json', change)
            self.invalid('engine_coverage', s, 'translation_context')

    def test_cleanup_must_be_confirmed(self):
        for change in (lambda e: e['cleanup'].update(confirmed=False),
                       lambda e: e['cleanup'].update(active_models_after=1)):
            s = self.text()
            s.edit(0, 'A', 'engine.json', change)
            self.invalid('cleanup', s, 'translation_context')

    def test_one_entry_per_start(self):
        for change in (lambda e: e['starts'][2].update(instance='gen2'),
                       lambda e: e['starts'][2].update(at_ms=2000),
                       lambda e: e['starts'][2].update(at_ms=1500),
                       lambda e: e['starts'][2].update(generation=2),
                       lambda e: e['starts'].append(dict(e['starts'][2]))):
            s = self.text()
            s.edit(1, 'B', 'engine.json', change)
            with self.assertRaises(ValueError) as caught:
                s.check('translation_context')
            self.assertIn(caught.exception.args[0], ('engine_conflict', 'engine'))

    def test_malformed_engine_file(self):
        for change in (lambda e: e.update(schema=2),
                       lambda e: e.update(schema=True),
                       lambda e: e.update(engine='shared'),
                       lambda e: e.update(tokens=21165),
                       lambda e: e.pop('revision'),
                       lambda e: e.update(revision='GEMMA'),
                       lambda e: e.update(model='Gemma 4'),
                       lambda e: e.update(attempt=True),
                       lambda e: e.update(device='tpu'),
                       lambda e: e['starts'][0].update(seq=2),
                       lambda e: e['starts'][0].update(batch=None),
                       lambda e: e['starts'][0].pop('ubatch'),
                       lambda e: e['starts'][0].update(ubatch=2048),
                       lambda e: e['starts'][0].update(ctx_effective=0),
                       lambda e: e['starts'][0].update(ctx_requested=10**7),
                       lambda e: e['starts'][0].update(instance='pid 1234 /proc'),
                       lambda e: e['starts'][0].update(status='likely'),
                       lambda e: e['starts'][0].update(reason='long_response'),
                       lambda e: e['starts'][0].update(new_tokens=4213),
                       lambda e: e['coverage'].update(gaps=-1),
                       lambda e: e['coverage'].update(complete='yes'),
                       lambda e: e.update(starts=[dict(e['starts'][0], seq=i+1, at_ms=i+1, generation=i+1,
                                                       instance=f'g{i}') for i in range(gate.MAX_STARTS+1)])):
            s = self.text()
            s.edit(0, 'B', 'engine.json', change)
            self.invalid('engine', s, 'translation_context')
        s = self.text()
        (s.folders[0]/'B'/'engine.json').write_text('[')
        self.assertRaises(ValueError, s.check, 'translation_context')

    def test_engine_symlink_rejected(self):
        s = self.text()
        target = s.folders[0]/'B'/'engine.json'
        real = s.root/'elsewhere.json'
        target.rename(real)
        target.symlink_to(real)
        self.invalid('missing_input', s, 'translation_context')

    def test_link_to_report(self):
        for change in (lambda e: e.update(job_id=e['job_id']+1000),
                       lambda e: e.update(attempt=2),
                       lambda e: e.update(device='cuda'),
                       lambda e: e.update(version='0.8.559')):
            s = self.text()
            s.edit(2, 'A', 'engine.json', change)
            self.invalid('engine_conflict', s, 'translation_context')

    def test_same_model_revision_in_both_legs(self):
        s = self.text()
        s.edit(1, 'B', 'engine.json', lambda e: e.update(revision='fedcba9876543210'))
        self.invalid('unmatched', s, 'translation_context')

    def test_fixed_batch_must_be_observed_in_both_legs(self):
        s = self.series('560/560')
        s.make(on(BATCH='1024'), on(BATCH='1024', TRANSLATION_CONTEXT='8192'), batch=1024)
        self.assertTrue(s.check('translation_context')['passed'])
        s.edit(0, 'A', 'engine.json', lambda e: e['starts'][1].update(batch=512, ubatch=512))
        self.assertIn('batch', s.check('translation_context')['reasons'])
        t = self.series('560/560')
        t.make(on(BATCH='512'), on(BATCH='512', TRANSLATION_CONTEXT='8192'), batch=512)
        t.edit(2, 'B', 'engine.json', lambda e: e['starts'][0].update(ubatch=256))
        self.assertIn('batch', t.check('translation_context')['reasons'])

    def test_automatic_batch_may_follow_context(self):
        s = self.text()
        s.edit(0, 'A', 'engine.json', lambda e: e['starts'][1].update(batch=512, ubatch=512, ctx_requested=2048,
                                                                       ctx_effective=2048))
        self.assertTrue(s.check('translation_context')['passed'])

    def test_trial_observations_still_required(self):
        for change in (lambda m: m.pop('batch_verified'),
                       lambda m: m.update(slowdown_verified=False),
                       lambda m: m.update(false_releases=1),
                       lambda m: m.pop('false_releases')):
            s = self.text()
            s.edit(1, 'B', 'trial.json', change)
            self.assertIn('text_evidence', s.check('translation_context')['reasons'])

    def test_speed_needs_verified_profile(self):
        s = self.series('560/560')
        s.make(on(LLM_SPEED='report'), on(LLM_SPEED='apply'))
        self.assertIn('text_evidence', s.check('speed')['reasons'])
        t = self.series('560/560')
        t.make(on(LLM_SPEED='report'), on(LLM_SPEED='apply'), meta=({}, {'speed_profile_verified': True}))
        self.assertTrue(t.check('speed')['passed'])
        u = self.series('560/560')
        u.make(on(LLM_SPEED='apply'), on(LLM_SPEED='apply'))
        self.invalid('settings', u, 'speed')

    def test_all_text_variants(self):
        for trial, settings in (('translation_context', on(TRANSLATION_CONTEXT='8192')),
                                ('final_context', on(FINAL_CONTEXT='8192')),
                                ('gemma_ctx', on(CPU_GEMMA_CTX='12288'))):
            s = self.series('560/560')
            s.make(OFF, settings)
            self.assertTrue(s.check(trial)['passed'], trial)
            t = self.series('560/560')
            t.make(OFF, settings, starts=(5, 4))
            self.assertEqual(t.check(trial)['reasons'], ['starts'], trial)


class Conditions(Base):
    def test_text_time_needs_ten_percent_and_every_pair(self):
        t = self.series('560/560')
        t.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        t.edit(0, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(srt_ms=320+470))
        t.edit(1, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(srt_ms=320+470))
        t.edit(2, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(srt_ms=320+470))
        self.assertIn('text_time', t.check('translation_context')['reasons'])
        u = self.series('560/560')
        u.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        u.edit(1, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(raw_ms=290, srt_ms=790))
        self.assertIn('text_time', u.check('translation_context')['reasons'])

    def test_elapsed_must_improve_in_every_pair(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        s.edit(2, 'B', 'report.json', lambda r: r['attempts'][0].update(elapsed_ms=1000))
        self.assertIn('elapsed', s.check('translation_context')['reasons'])

    def test_quality_byte_for_byte(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        with (s.folders[1]/'B'/'output.srt').open('ab') as stream:
            stream.write(b' ')
        outcome = s.check('translation_context')
        self.assertIn('quality', outcome['reasons'])
        self.assertNotIn(SECRET, json.dumps(outcome))
        t = self.series('559/560')
        t.make(OFF, OFF)
        t.edit(0, 'B', 'quality.json', lambda q: q['display_times'].append('x'))
        self.assertIn('quality', t.check('baseline')['reasons'])

    def test_watch_and_trial_base_checks_kept(self):
        for name, change, code in (
                ('watch.json', lambda w: w.update(complete=False), 'observation'),
                ('watch.json', lambda w: w.update(samples=45), 'observation'),
                ('watch.json', lambda w: w['owners']['engine'].update(missing=1), 'observation'),
                ('watch.json', lambda w: w['owners']['engine'].update(final_children=2), 'observation'),
                ('watch.json', lambda w: w.update(observed_ms=46000, new_field={'engine_generations': 3}), 'observation'),
                ('trial.json', lambda m: m.update(restarted=True), 'coverage'),
                ('trial.json', lambda m: m.update(memory_ok=False), 'coverage'),
                ('trial.json', lambda m: m.update(active_after=True), 'coverage'),
                ('report.json', lambda r: r['attempts'][0].update(cleanup='failed'), 'cleanup'),
                ('report.json', lambda r: r['attempts'][0]['memory'].update(oom_kill=1), 'cleanup')):
            s = self.series('560/560')
            s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
            s.edit(1, 'A', name, change)
            self.invalid(code, s, 'translation_context')

    def test_new_watch_fields_are_accepted(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        s.edit(0, 'A', 'watch.json', lambda w: w.update(interval_ms=1000, gaps=0, owners_detail={'x': 1}))
        self.assertTrue(s.check('translation_context')['passed'])

    def test_retry_attempt_is_not_hidden(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))

        def second(r):
            first = copy.deepcopy(r['attempts'][0])
            first['outcome'] = 'failed'
            r['attempts'][0]['number'] = 2
            first['number'] = 1
            r['attempts'].insert(0, first)
        s.edit(2, 'B', 'report.json', second)
        self.invalid('attempt', s, 'translation_context')


class SpeechAndCombined(Base):
    NB = ({'nb_whisper_loads': 7}, {'nb_whisper_loads': 5, 'nb_reuse_gap_done': 2, 'nb_reuse_retry_done': 1})

    def make(self, trial, b_settings, metrics, **kw):
        s = self.series('560/560')
        s.make(OFF, b_settings, metrics=metrics, starts=(None, None), **kw)
        return s

    def test_nb_variants(self):
        for trial, value in (('nb_gap', 'gap'), ('nb_retry', 'retry'), ('nb_both', 'both')):
            s = self.make(trial, on(REUSE_NB=value), self.NB)
            self.assertTrue(s.check(trial)['passed'], trial)
        s = self.make('nb_gap', on(REUSE_NB='gap'), ({'nb_whisper_loads': 7}, {'nb_whisper_loads': 5}))
        self.assertEqual(s.check('nb_gap')['reasons'], ['unconfirmed_reuse'])
        t = self.make('nb_both', on(REUSE_NB='both'),
                      ({'nb_whisper_loads': 7}, {'nb_whisper_loads': 5, 'nb_reuse_gap_done': 2}))
        self.assertEqual(t.check('nb_both')['reasons'], ['unconfirmed_reuse'])
        u = self.make('nb_gap', on(REUSE_NB='gap'),
                      ({'nb_whisper_loads': 5}, {'nb_whisper_loads': 5, 'nb_reuse_gap_done': 2}))
        self.assertEqual(u.check('nb_gap')['reasons'], ['starts'])

    def test_nb_raw_must_improve(self):
        s = self.make('nb_gap', on(REUSE_NB='gap'), self.NB)
        s.edit(1, 'B', 'report.json', lambda r: r['attempts'][0]['metrics'].update(raw_ms=400))
        self.assertIn('raw', s.check('nb_gap')['reasons'])

    def test_nb_needs_no_engine_evidence(self):
        s = self.make('nb_gap', on(REUSE_NB='gap'), self.NB)
        self.assertNotIn('text_starts', s.check('nb_gap')['results'])

    def test_parakeet(self):
        good = ({'svc_parakeet_parakeet_loads': 3}, {'svc_parakeet_parakeet_loads': 2, 'parakeet_received': 1})
        s = self.make('parakeet', on(REUSE_PARAKEET='1'), good)
        self.assertTrue(s.check('parakeet')['passed'])
        bad = ({'svc_parakeet_parakeet_loads': 3}, {'svc_parakeet_parakeet_loads': 2, 'parakeet_received': 1,
                                                   'parakeet_missed': 1})
        t = self.make('parakeet', on(REUSE_PARAKEET='1'), bad)
        self.assertEqual(t.check('parakeet')['reasons'], ['unconfirmed_reuse'])

    def test_defer(self):
        hit = ({'large_v3_loads': 2, 'map_hits': 1}, {'large_v3_loads': 1, 'map_hits': 1, 'deferred_primary': 1})
        s = self.make('defer_hit', on(DEFER_PRIMARY='1'), hit)
        self.assertTrue(s.check('defer_hit')['passed'])
        miss = ({'large_v3_loads': 2}, {'large_v3_loads': 2, 'deferred_primary': 1})
        t = self.make('defer_miss', on(DEFER_PRIMARY='1'), miss)
        self.assertTrue(t.check('defer_miss')['passed'])
        u = self.make('defer_miss', on(DEFER_PRIMARY='1'), hit)
        self.assertIn('map', u.check('defer_miss')['reasons'])
        v = self.make('defer_miss', on(DEFER_PRIMARY='1'), miss)
        v.edit(0, 'B', 'report.json', lambda r: r['attempts'][0].update(elapsed_ms=1001))
        self.assertIn('regression', v.check('defer_miss')['reasons'])

    def test_nb_requires_an_observed_reserve(self):
        s = self.make('nb_gap', on(REUSE_NB='gap'), self.NB)
        s.edit(1, 'B', 'watch.json', lambda w: w['owners']['worker']['cgroup'].update(reserve_bytes=0))
        self.invalid('observation', s, 'nb_gap')

    def test_combined_560(self):
        settings = on(TRANSLATION_CONTEXT='8192', REUSE_NB='gap')
        s = self.series('560/560')
        s.make(OFF, settings, metrics=self.NB)
        self.assertTrue(s.check('combined')['passed'])
        s.edit(0, 'B', 'report.json', lambda r: (r['attempts'][0]['metrics'].update(srt_ms=900),
                                                 r['attempts'][0].update(elapsed_ms=950)))
        self.assertIn('srt', s.check('combined')['reasons'])
        t = self.series('560/560')
        t.make(OFF, OFF)
        self.invalid('settings', t, 'combined')
        u = self.series('560/560')
        u.make(OFF, on(REUSE_NB='gap'), metrics=self.NB, starts=(None, None))
        self.assertTrue(u.check('combined')['passed'])  # no text setting: no engine evidence needed

    def test_candidate_559_560(self):
        s = self.series('559/560')
        s.make(OFF, on(CPU_GEMMA_CTX='12288'))
        self.assertTrue(s.check('candidate')['passed'])
        t = self.series('559/560')
        t.make(OFF, on(CPU_GEMMA_CTX='12288'), starts=(5, None))
        self.assertIn('text_evidence', t.check('candidate')['reasons'])
        u = self.series('559/560')
        u.make(OFF, on(CPU_GEMMA_CTX='12288'), metrics=({'ml_gemma_starts': 4}, {}))
        self.invalid('engine_conflict', u, 'candidate')

    def test_baseline_559_560(self):
        s = self.series('559/560')
        s.make(OFF, OFF, scale=(10, 10), starts=(None, None))
        outcome = s.check('baseline')
        self.assertTrue(outcome['passed'], outcome)
        s.edit(1, 'B', 'report.json', lambda r: r['attempts'][0].update(elapsed_ms=1001))
        self.assertIn('regression', s.check('baseline')['reasons'])


class CommandLine(Base):
    def run_tool(self, *args):
        process = subprocess.run([sys.executable, '-B', str(ROOT/'tools'/'model_load_check.py'), *map(str, args)],
                                 capture_output=True, text=True, timeout=60)
        return process.returncode, json.loads(process.stdout)

    def test_new_pair_and_codes(self):
        s = self.series('560/560')
        s.make(OFF, on(TRANSLATION_CONTEXT='8192'))
        code, answer = self.run_tool('--pair', '560/560', 'translation_context', *s.folders)
        self.assertEqual((code, answer['passed']), (0, True))
        s.edit(0, 'B', 'engine.json', lambda e: e['coverage'].update(gaps=2))
        code, answer = self.run_tool('--pair', '560/560', 'translation_context', *s.folders)
        self.assertEqual((code, answer), (1, dict(passed=False, reasons=['invalid_input', 'engine_coverage'])))
        code, answer = self.run_tool('--pair', '558/560', 'translation_context', *s.folders)
        self.assertEqual(answer['reasons'], ['invalid_input', 'pair'])

    def test_default_output_unchanged(self):
        s = self.series('558/559')
        s.make(legacy=True)
        code, answer = self.run_tool('combined', *s.folders)
        self.assertEqual((code, answer['passed']), (0, True))
        self.assertNotIn('pair', answer)
        (s.folders[0]/'order.txt').write_text('BA')
        self.assertEqual(self.run_tool('combined', *s.folders), (1, dict(passed=False, reasons=['invalid_input'])))
        code, answer = self.run_tool('--pair', '558/559', 'combined', *s.folders)
        self.assertEqual(answer, dict(passed=False, reasons=['invalid_input', 'order']))


if __name__ == '__main__':
    unittest.main()
