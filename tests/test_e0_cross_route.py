import copy
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import e0_harness as e0  # noqa: E402

BASELINE_REV = 'f33820ffb73074bc91d23de80014558ee200ca63'
# Divergences the pristine baseline must still show. If the harness stops seeing them on the
# reviewed revision it has lost sensitivity (negative control for the harness itself).
BASELINE_MUST_DIVERGE = (
    'A02.restart_preserves_file', 'A02.decoder_overlap', 'A02.seam', 'A02.vote', 'A02.tail',
    'A01.music_gate.route_parity',
    'A01.verify.qwen_text_en.device_mismatch_rejected',
    'A01.verify.qwen_text_ta.device_mismatch_rejected',
    'A01.verify.qwen_text_ta.audio_mismatch_rejected',
    'A01.verify.cloud_whisper_client.model_mismatch_rejected',
)


def _run(root):
    result = e0.run_probes(root)
    result['classification'] = e0.classify(result['evaluation'])
    return result


class CurrentTreeCrossRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = _run(ROOT)
        cls.evaluation = cls.result['evaluation']

    def state(self, check):
        self.assertIn(check, self.evaluation, f'{check} saknas i utvärderingen')
        return self.evaluation[check]['state']

    def test_every_probe_ran(self):
        for name, probe in self.result['probes'].items():
            with self.subTest(probe=name):
                self.assertEqual(probe.get('status'), e0.STATUS_OK, probe.get('error'))
        self.assertEqual(self.result['classification']['inconclusive'], [])

    def test_sandbox_isolation(self):
        for check in ('A00.isolation.network_refused', 'A00.isolation.temp_workdir', 'A00.isolation.modules_from_source'):
            with self.subTest(check=check):
                self.assertEqual(self.state(check), 'pass', self.evaluation[check]['detail'])

    def test_traceability_matches_the_files_on_disk(self):
        header = self.result['header']
        self.assertEqual(header['tree_sha256'], e0.tree_digest(ROOT))
        self.assertEqual(header['fixture_sha256'], e0.fixture_digest())
        self.assertEqual(header['harness_sha256'], e0.file_sha(e0.__file__))
        traces = [t for probe in self.result['probes'].values() for t in probe.get('trace', [])]
        self.assertTrue(traces)
        for item in traces:
            with self.subTest(file=item['file']):
                path = ROOT / item['file']
                # Other work may edit a file between probe and assertion; only a stable file is compared.
                if e0.file_sha(path) == item['sha256'] and item['line']:
                    self.assertLessEqual(item['line'], len(path.read_text(encoding='utf-8').splitlines()))

    def test_route_admission_and_negative_controls(self):
        self.assertEqual(self.state('A01.route_admission.all_routes'), 'pass')
        self.assertEqual(self.state('A01.route_admission.negative_controls_rejected'), 'pass')

    def test_positive_controls_accept_correct_answers_on_every_route(self):
        for reader in self.result['probes']['verify']['readers']:
            with self.subTest(reader=reader):
                self.assertEqual(self.state(f'A01.verify.{reader}.correct_accepted'), 'pass',
                                 self.evaluation[f'A01.verify.{reader}.correct_accepted']['detail'])

    def test_tampered_audio_rejected_where_baseline_already_rejected(self):
        for reader in ('ctc_spanish', 'cloud_whisper_client'):
            with self.subTest(reader=reader):
                self.assertEqual(self.state(f'A01.verify.{reader}.audio_mismatch_rejected'), 'pass')
                self.assertEqual(self.state(f'A01.verify.{reader}.device_mismatch_rejected'), 'pass')

    def test_identical_rows_give_identical_srt_on_every_route(self):
        self.assertEqual(self.state('A01.srt_export.byte_parity'), 'pass')
        self.assertEqual(self.state('A02.srt_export.meaning_preserved'), 'pass')
        self.assertEqual(self.state('A02.srt_export.words_preserved'), 'pass')
        self.assertEqual(self.state('A02.srt_export.timing_valid'), 'pass')

    def test_music_switch_off_never_runs_the_gate(self):
        self.assertEqual(self.state('A01.music_gate.respects_switch_off'), 'pass')

    def test_no_unknown_divergence(self):
        classification = self.result['classification']
        details = {k: self.evaluation[k]['detail'] for k in classification['unknown_divergences']}
        self.assertEqual(classification['unknown_divergences'], [], details)
        if classification['resolved_known']:
            print('\nE0 löst sedan baslinjen:', ', '.join(classification['resolved_known']), file=sys.stderr)

    def test_exact_known_route_differences(self):
        divergent = {k: v['detail'] for k, v in self.evaluation.items() if v['state'] != 'pass'}
        self.assertEqual(divergent, {})


class HarnessSelfTests(unittest.TestCase):

    evaluation = {'A01.x': {'state': 'pass', 'detail': {}}, 'A01.y': {'state': 'divergence', 'detail': {}},
                  'A01.z': {'state': 'pass', 'detail': {}}}
    header = {'tree_sha256': 'a', 'fixture_sha256': 'f'}

    def test_classify_separates_known_unknown_and_resolved(self):
        result = e0.classify(self.evaluation, known={'A01.y': 'r', 'A01.z': 'r'})
        self.assertEqual(result['known_divergences'], ['A01.y'])
        self.assertEqual(result['resolved_known'], ['A01.z'])
        self.assertEqual(e0.classify(self.evaluation, known={})['unknown_divergences'], ['A01.y'])

    def test_compare_reports_fixed_regressed_and_lost(self):
        before = {'header': self.header, 'evaluation': self.evaluation}
        after = copy.deepcopy(before)
        after['header'] = dict(self.header, tree_sha256='b')
        after['evaluation']['A01.y']['state'] = 'pass'
        after['evaluation']['A01.x']['state'] = 'divergence'
        del after['evaluation']['A01.z']
        diff = e0.compare(before, after)
        self.assertEqual((diff['fixed'], diff['regressed'], diff['lost']), (['A01.y'], ['A01.x'], ['A01.z']))
        self.assertFalse(diff['same_tree'])
        self.assertTrue(diff['same_fixture'])

    def test_failed_positive_control_makes_rejections_inconclusive(self):
        payload = {'probes': {'verify': {'status': 'ok', 'readers': {'r': {
            'cpu': {'correct': {'accepted': False}, 'device_mismatch': {'accepted': False},
                    'model_mismatch': {'accepted': False}, 'audio_mismatch': {'accepted': False}}}}}}}
        evaluation = e0.evaluate(payload)
        self.assertEqual(evaluation['A01.verify.r.correct_accepted']['state'], 'divergence')
        self.assertEqual(evaluation['A01.verify.r.device_mismatch_rejected']['state'], 'inconclusive')

    def test_probe_failure_is_inconclusive_not_pass(self):
        evaluation = e0.evaluate({'probes': {'music_gate': {'status': 'not_found'}}})
        self.assertEqual(evaluation['A01.music_gate.probe']['state'], 'inconclusive')
        self.assertNotIn('A01.music_gate.route_parity', evaluation)

    def test_known_divergences_cite_a_review_section(self):
        for check, reason in e0.KNOWN_DIVERGENCES.items():
            with self.subTest(check=check):
                self.assertRegex(reason, r'Del \d|Sammanställning')


def _has_baseline():
    if shutil.which('git') is None or not (ROOT / '.git').exists():
        return False
    return subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', BASELINE_REV + '^{commit}'],
                          capture_output=True).returncode == 0


@unittest.skipUnless(_has_baseline(), 'granskad baslinje saknas i git')
class PristineBaselineTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tree = e0.pristine_tree(BASELINE_REV)
        cls.baseline = _run(cls.tree)
        cls.current = _run(ROOT)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tree, ignore_errors=True)

    def test_baseline_is_traceable_to_the_reviewed_revision(self):
        self.assertEqual(self.baseline['header']['revision'], BASELINE_REV)
        self.assertEqual(self.baseline['header']['fixture_sha256'], self.current['header']['fixture_sha256'])

    def test_harness_still_sees_the_reviewed_divergences(self):
        for check in BASELINE_MUST_DIVERGE:
            with self.subTest(check=check):
                self.assertEqual(self.baseline['evaluation'][check]['state'], 'divergence')

    def test_baseline_has_no_unknown_or_inconclusive_result(self):
        self.assertEqual(self.baseline['classification']['unknown_divergences'], [])
        self.assertEqual(self.baseline['classification']['inconclusive'], [])

    def test_no_check_regressed_or_was_lost_since_baseline(self):
        diff = e0.compare(self.baseline, self.current)
        self.assertEqual(diff['regressed'], [], diff['checks'])
        self.assertEqual(diff['lost'], [], diff['checks'])


if __name__ == '__main__':
    unittest.main()
