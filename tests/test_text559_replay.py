import contextlib
import gc
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'ai'), str(ROOT / 'tools')]
import pipeline_text_replay as r            # noqa: E402
import model_load_replay as tool       # noqa: E402

CASE = r.SYNTHETIC_CASES[0]


def run(document, **kwargs):
    return r.replay(document, **kwargs)


def one(case, **kwargs):
    return run({'format': r.FORMAT, 'version': 1, 'cases': [case]}, **kwargs)['cases'][0]


class VariantTests(unittest.TestCase):
    def test_reference_sequence_gives_the_plan_table(self):
        result = one(CASE)
        self.assertEqual({v: result['variants'][v]['starts'] for v in r.VARIANTS}, CASE['expected_starts'])
        self.assertEqual({v: result['variants'][v]['status'] for v in r.VARIANTS}, dict.fromkeys(r.VARIANTS, 'complete'))

    def test_a_and_c_have_the_same_speed_warnings_per_block_and_only_c_saves_the_release_coincidence(self):
        a, c = (one(CASE)['variants'][v] for v in 'AC')
        self.assertEqual(a['warnings_per_block'], c['warnings_per_block'])
        self.assertEqual((a['slow_releases'], c['slow_releases']), (1, 1))
        self.assertEqual((a['context_reloads'], c['context_reloads']), (3, 2))
        self.assertEqual(c['final_context_changed'], 2)
        self.assertEqual(c['guard_suppressed_releases'], 1)            # same context: an independent reference exists
        self.assertEqual(a['guard'].get('no_reference'), 1)            # context changed at the repair: no reference, ordinary decision

    def test_verified_counts_remove_the_false_release(self):
        b, d = (one(CASE)['variants'][v] for v in 'BD')
        self.assertEqual((b['slow_releases'], d['slow_releases'], b['legacy_warnings']), (0, 0, 0))
        self.assertNotIn('suppressed', b['guard'])

    def test_a_verified_collapse_is_released_in_every_variant(self):
        result = one(r.SYNTHETIC_CASES[1])
        for variant in r.VARIANTS:
            self.assertEqual(result['variants'][variant]['slow_releases'], 1)
        self.assertEqual(result['variants']['A']['guard'].get('kept'), 1)

    def test_inflated_current_value_hides_the_collapse_from_the_guard_only(self):
        a = one(r.SYNTHETIC_CASES[2])['variants']['A']
        self.assertEqual((a['slow_releases'], a['guard_suppressed_releases']), (1, 1))
        self.assertEqual(a['new_rule'].get('low_unprofiled'), 1)

    def test_b_and_d_without_verified_counts_are_insufficient_and_say_why(self):
        case = json.loads(json.dumps(CASE))
        for event in case['events']:
            if event['kind'] == 'call':
                event['computed_tokens'] = None
        result = one(case)
        for variant in 'BD':
            self.assertEqual(result['variants'][variant]['status'], 'insufficient')
            self.assertIn('unverified_long_calls', result['variants'][variant]['reasons'])
        self.assertEqual(result['variants']['A']['status'], 'complete')

    def test_batch_trial_only_in_final_steps(self):
        for batch, changed in (('auto', 0), ('512', 7), ('1024', 7)):
            with self.subTest(batch=batch):
                variant = one(CASE, batch=batch)['variants']['A']
                self.assertEqual(variant['batch_changed'], changed)
        self.assertEqual(one(CASE, batch='512')['variants']['A']['starts'], 5)

    def test_engine_batch_is_verified_only_for_unchanged_requests(self):
        case = {'device': 'cpu', 'events': [
            {**r._call('final_review', 8192, 3000, 36.0, batch=512), 'engine_batch': 512},
            {**r._call('final_review', 4096, 3000, 36.0, batch=512), 'engine_batch': 1024},
            {**r._call('final_review', 2048, 900, 36.0), 'engine_batch': 512}]}
        a = one(case)['variants']['A']
        self.assertEqual((a['batch_verified'], a['batch_mismatch'], a['batch_auto_observed']), (1, 1, 1))
        c = one(case)['variants']['C']                                  # 4096 -> 8192 joins the first load: no new start to verify
        self.assertEqual((c['starts'], c['batch_verified'], c['batch_mismatch'], c['batch_auto_observed']), (2, 1, 0, 1))
        c = one(case, batch='1024')['variants']['C']
        self.assertEqual((c['starts'], c['batch_verified'], c['batch_not_observed']), (2, 0, 2))

    def test_final_context_mirror_keeps_other_budgets_models_and_devices(self):
        call = dict(r._call('final_review', 4096, 3000, 36.0))
        self.assertEqual(r.final_context(call, 'cpu'), (8192, True))
        for change, device in ((dict(num_ctx=2048), 'cpu'), (dict(num_ctx=12288), 'cpu'), (dict(model='gemma3:12b'), 'cpu'),
                               (dict(phase='translation'), 'cpu'), ({}, 'cuda')):
            with self.subTest(change=change, device=device):
                self.assertFalse(r.final_context({**call, **change}, device)[1])

    def test_final_context_mirror_matches_the_worker_source(self):
        source = (ROOT / 'ai' / 'worker.py').read_text(encoding='utf-8')
        self.assertIn("ctx not in ((4096,) if target == 8192 else (2048, 4096, 8192))", source)
        self.assertIn("request.get('model') != 'gemma4:12b'", source)
        self.assertIn('context_policy.plan(', source)
        self.assertEqual(r.FINAL_PHASES, r.context_policy.FINAL)
        for phase in r.FINAL_PHASES:
            self.assertEqual(r.context_policy.decide(
                'final', phase=phase, model=r.FINAL_MODEL, revision=r.context_policy.CPU.revision, capacity=True, device='cpu',
                ctx=4096, batch=None, bound=3000, predict=1024), (r.FINAL_CONTEXT, 'raised'))
        self.assertEqual(r.FINAL_PHASES, ('final_review', 'english_final_review'))

    def test_unconfirmed_unload_and_cold_are_reported(self):
        case = {'device': 'cpu', 'events': [r._call('final_review', 8192, 3000, 36.0), {'kind': 'unload', 'confirmed': False},
                                            r._call('final_review', 8192, 3000, 36.0)]}
        a = one(case)['variants']['A']
        self.assertEqual((a['starts'], a['uncertain_starts']), (2, 1))


class LinkTests(unittest.TestCase):
    def engine(self, *records):
        return {'format': r.ENGINE_FORMAT, 'version': 1, 'records': list(records)}

    def case(self):
        return {'id': 'k', 'device': 'cpu', 'events': [
            {**r._call('final_review', 8192, 4079, computed=None, ns=26_441_000_000), 'computed_tokens': None, 'key': 'n1'},
            {**r._call('final_review', 8192, 3000, 36.0), 'computed_tokens': None, 'key': 'n2'}]}

    def test_exact_key_and_reported_count_link_engine_values(self):
        engine = self.engine({'case': 'k', 'key': 'n1', 'computed_tokens': 892, 'prompt_ns': 26_441_000_000, 'reported_tokens': 4079})
        with self.assertRaisesRegex(ValueError, 'ambiguous_case'):
            run({'format': r.FORMAT, 'version': 1, 'cases': [self.case(), self.case()]}, engine=engine)
        result = run({'format': r.FORMAT, 'version': 1, 'cases': [self.case()]}, engine=engine)['cases'][0]
        self.assertEqual(result['problems'], {})
        self.assertEqual(result['variants']['B']['new_rule'].get('short'), 1)

    def test_ambiguous_mismatched_or_conflicting_links_are_rejected(self):
        cases = {
            'ambiguous_engine_record': self.engine(*[{'case': 'k', 'key': 'n1', 'computed_tokens': 892, 'prompt_ns': 10**9,
                                                       'reported_tokens': 4079}] * 2),
            'reported_mismatch': self.engine({'case': 'k', 'key': 'n1', 'computed_tokens': 892, 'prompt_ns': 10**9, 'reported_tokens': 4000}),
            'invalid_engine_record': self.engine({'case': 'k', 'key': 'n1', 'computed_tokens': 5000, 'prompt_ns': 10**9, 'reported_tokens': 4079}),
            'unlinked_engine_record': self.engine({'case': 'k', 'key': 'zz', 'computed_tokens': 1, 'prompt_ns': 1, 'reported_tokens': 1})}
        for problem, engine in cases.items():
            with self.subTest(problem):
                result = run({'format': r.FORMAT, 'version': 1, 'cases': [self.case()]}, engine=engine)['cases'][0]
                self.assertIn(problem, result['problems'])
        case = self.case()
        case['events'][0]['computed_tokens'] = 900
        engine = self.engine({'case': 'k', 'key': 'n1', 'computed_tokens': 892, 'prompt_ns': 26_441_000_000, 'reported_tokens': 4079})
        self.assertIn('conflicting_sources', run({'format': r.FORMAT, 'version': 1, 'cases': [case]}, engine=engine)['cases'][0]['problems'])

    def test_duplicate_call_keys_are_ambiguous(self):
        case = self.case()
        case['events'][1]['key'] = 'n1'
        self.assertEqual(one(case)['problems'].get('ambiguous_key'), 2)

    def test_malformed_events_are_counted_not_repaired(self):
        case = {'device': 'cpu', 'events': [{'kind': 'call', 'model': 'gemma4:12b', 'num_ctx': 8192, 'reported_tokens': 3000.0, 'prompt_ns': 1},
                                            {'kind': 'call', 'model': 'gemma4:12b', 'num_ctx': 8192, 'reported_tokens': True, 'prompt_ns': 1},
                                            {'kind': 'mystery'}, {'kind': 'unload'}]}
        result = one(case)
        self.assertEqual(result['problems'], {'invalid_call': 2, 'invalid_unload': 1, 'unknown_event': 1})
        self.assertEqual(result['variants']['A']['status'], 'insufficient')

    def test_wrong_documents_are_refused(self):
        for document in ({}, {'format': r.FORMAT, 'version': 2, 'cases': []}, {'format': 'x', 'version': 1, 'cases': []}):
            with self.assertRaises(ValueError):
                run(document)
        with self.assertRaises(ValueError):
            run(r.synthetic_document(), engine={'format': 'x'})
        with self.assertRaises(ValueError):
            run(r.synthetic_document(), batch='256')


class LogTests(unittest.TestCase):
    def test_worker_log_lines_become_cases_with_blocks_and_ordinal_keys(self):
        lines = [json.dumps(x) for x in (
            {'event': 'model_start', 'job_id': 7, 'phase': 'final_review'},
            {'event': 'model_complete', 'job_id': 7, 'phase': 'final_review', 'model': 'gemma4:12b', 'requested_ctx': 4096, 'num_ctx': 8192,
             'num_batch': None, 'prompt_eval_count': 4079, 'prompt_eval_seconds': 26.441, 'done_reason': 'stop',
             'text_speed': {'basis': 'response', 'computed_tokens': 892}},
            {'event': 'text_speed_block', 'job_id': 7, 'released': True},
            {'event': 'model_complete', 'job_id': 7, 'done_reason': 'unload'},
            {'event': 'model_complete', 'job_id': 8, 'phase': 'translation', 'model': 'gemma4:12b', 'num_ctx': 2048,
             'prompt_eval_count': 900, 'prompt_eval_seconds': 25.0, 'done_reason': 'stop'})] + ['not json', 'VARNING: text']
        document = r.cases_from_worker_log(lines, device='cpu')
        self.assertEqual([c['id'] for c in document['cases']], ['job-7', 'job-8'])
        events = document['cases'][0]['events']
        self.assertEqual([e['kind'] for e in events], ['call', 'block', 'unload'])
        self.assertEqual((events[0]['num_ctx'], events[0]['computed_tokens'], events[0]['key'], events[0]['prompt_ns']), (4096, 892, 'n1', 26_441_000_000))
        summary = run(document)
        self.assertIn('no_block_markers', summary['cases'][1]['variants']['A']['reasons'])


class ToolTests(unittest.TestCase):
    def setUp(self):
        # Flush objects from previous fixtures before capturing CLI stderr.
        gc.collect()

    def test_synthetic_summary_contains_no_names_and_writes_only_a_new_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'summary.json'
            self.assertEqual(tool.main(['--synthetic', '--out', str(target)]), 0)
            summary = json.loads(target.read_text())
            self.assertEqual(summary['totals']['D']['starts'] < summary['totals']['A']['starts'], True)
            self.assertNotIn('reference-sequence', target.read_text())
            self.assertEqual([c['case'] for c in summary['cases']], ['case-1', 'case-2', 'case-3'])
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(tool.main(['--synthetic', '--out', str(target)]), 2)          # never overwrites
            self.assertEqual(error.getvalue().strip(), 'model_load_replay: FileExistsError')
            link = Path(folder) / 'link.json'
            link.symlink_to(Path(folder) / 'elsewhere.json')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(['--synthetic', '--out', str(link)]), 2)
            self.assertFalse((Path(folder) / 'elsewhere.json').exists())

    def test_protected_folders_and_bad_input_are_refused_without_echo(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(['--synthetic', '--out', '/config/x.json']), 2)
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / 'HEMLIG-TITEL.json'
            bad.write_text('{"format": "x"}')
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(tool.main([str(bad)]), 2)
            self.assertNotIn('HEMLIG', error.getvalue())

    def test_document_and_engine_files(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / 'cases.json'
            cases.write_text(json.dumps(r.synthetic_document()))
            engine = Path(folder) / 'engine.json'
            engine.write_text(json.dumps({'format': r.ENGINE_FORMAT, 'version': 1, 'records': []}))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(tool.main([str(cases), '--engine', str(engine), '--batch', '1024']), 0)
            summary = json.loads(output.getvalue())
            self.assertEqual((summary['batch'], summary['source'], summary['synthetic']), ('1024', 'document', False))

    def test_standalone_without_network_or_outside_libraries(self):
        script = ("import socket, sys\n"
                  "def no(*a, **k): raise SystemExit('network')\n"
                  "socket.socket = no; socket.create_connection = no\n"
                  f"sys.argv = ['x', '--synthetic']\n"
                  f"sys.path.insert(0, {str(ROOT / 'tools')!r})\n"
                  "import model_load_replay\n"
                  "code = model_load_replay.main()\n"
                  "allowed = {'inference_speed', 'pipeline_text_speed', 'pipeline_text_replay', 'model_load_replay', '__main__'}\n"
                  "local = {m for m, v in sys.modules.items() if getattr(v, '__file__', None) and 'site-packages' in v.__file__}\n"
                  "print('EXTERNAL', sorted(local)); raise SystemExit(code)\n")
        done = subprocess.run([sys.executable, '-B', '-I', '-c', script], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('EXTERNAL []', done.stdout)


if __name__ == '__main__':
    unittest.main()
