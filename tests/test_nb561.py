from functools import partial
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import reader_reuse as nb

READER = {'id': 'nb-norwegian', 'language': 'no', 'kind': 'whisper', 'name': 'NbAiLab/nb-whisper-large'}
EVENTS = 'high 0\nmax {max}\noom 0\noom_kill 0\n'
STAT = 'anon 1\nfile 2\npgscan_direct {scan}\npgsteal_direct {steal}\n'
VMSTAT = 'nr_free_pages 9\npgscan_direct {host}\npgsteal_direct 5\n'


class Models:

    def __init__(self):
        self.active = object()
        self.active_settings = (('NbAiLab/nb-whisper-large',), {'device': 'cpu', 'compute_type': 'int8'})
        self.released = []

    def release_whisper(self, reason=None):
        self.released.append(reason)
        self.active = None


class Host:

    def __init__(self, folder):
        self.root, self.psi, self.vmstat = folder/'cg', folder/'pressure-memory', folder/'vmstat'
        self.root.mkdir()
        self.set()

    def set(self, max=0, scan=10, steal=8, host=100):
        (self.root/'memory.events').write_text(EVENTS.format(max=max))
        (self.root/'memory.stat').write_text(STAT.format(scan=scan, steal=steal))
        self.vmstat.write_text(VMSTAT.format(host=host))

    def read(self):
        return nb.pressure(self.root, self.psi, self.vmstat)


class PressureSourceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.host = Host(Path(folder.name))

    def test_direct_reclaim_only_when_psi_is_absent_on_both_sides(self):
        self.assertEqual(self.host.read(), ('reclaim', 0, 0, 0, 0, 10, 8, 100))
        self.host.psi.write_text('some avg10=0.00 total=5\n')
        self.assertEqual(self.host.read(), (None,))
        (self.host.root/'memory.pressure').write_text('some avg10=0.00 total=7\n')
        self.assertEqual(self.host.read(), (0, 0, 0, 0, 7))

    def test_unreadable_psi_is_unknown_not_absent(self):
        (self.host.root/'memory.pressure').mkdir()
        self.assertEqual(self.host.read(), (None,))

    def test_missing_or_invalid_counters_are_unknown(self):
        for name, text in (('memory.stat', 'pgscan_direct 1\n'), ('memory.stat', 'pgscan_direct -1\npgsteal_direct 0'),
                           ('memory.events', 'high 0\nmax 0\noom 0\n'), ('memory.events', 'high x\nmax 0\noom 0\noom_kill 0')):
            with self.subTest(name=name, text=text):
                self.host.set()
                (self.host.root/name).write_text(text)
                self.assertEqual(self.host.read(), (None,))
        self.host.set()
        self.host.vmstat.write_text('pgscan_direct_normal 4\n')
        self.assertEqual(self.host.read(), (None,))
        self.host.vmstat.unlink()
        self.assertEqual(self.host.read(), (None,))


class PressureChangeTests(unittest.TestCase):
    def test_same_source_unchanged_changed_or_unknown(self):
        base = ('reclaim', 0, 0, 0, 0, 10, 8, 100)
        self.assertIsNone(nb.pressure_change(base, base))
        self.assertIsNone(nb.pressure_change((0, 0, 0, 0, 7), (0, 0, 0, 0, 7)))
        for index in range(1, len(base)):
            after = base[:index] + (base[index] + 1,) + base[index + 1:]
            self.assertEqual(nb.pressure_change(base, after), 'pressure_changed')
            self.assertEqual(nb.pressure_change(after, base), 'pressure_unknown')
        for before, after in (((None,), (None,)), (base, (None,)), ((None,), base), ((), ()),
                              (base, (0, 0, 0, 0, 10, 8, 100)), ((0, 0, 0, 0, 7), base)):
            self.assertEqual(nb.pressure_change(before, after), 'pressure_unknown')


class RejectionTests(unittest.TestCase):

    def run_window(self, samples, offer=False, budget=True, receiver=READER):
        models, plan, added = Models(), {}, []
        with patch.object(nb, 'MODE', frozenset({'gap'})), \
                patch.object(nb, 'revision', return_value='a' * 40), \
                patch.object(nb, 'budget_ok', return_value=budget), \
                patch.object(nb, 'pressure', side_effect=samples), \
                patch.object(nb.performance, 'add', side_effect=lambda key, value=1: added.append(key)):
            with nb.window(models, 'gap', {'id': 7}, 'cpu', plan):
                with nb.attempt(models, 'gap', {'id': 7}, READER):
                    pass
                if offer:
                    nb.offer(models, 'gap', receiver)
                    nb.received(models)
        return plan['model_reuse']['transitions'][0], added, models

    def test_no_handover_between_norwegian_languages(self):
        for language in ('nn', None, 'sv'):
            result, _, models = self.run_window([(0, 0)] * 3, offer=True, receiver=dict(READER, language=language))
            self.assertEqual(result['reason'], 'other_reader')
            self.assertIsNone(models.active)
        self.assertFalse(nb.eligible({key:value for key,value in READER.items() if key != 'language'}))

    def test_unchanged_fallback_holds_and_is_received(self):
        sample = ('reclaim', 0, 0, 0, 0, 10, 8, 100)
        record, added, models = self.run_window([sample] * 3, offer=True)
        self.assertEqual(record['outcome'], 'done')
        self.assertFalse([k for k in added if k.startswith(('nb_pressure', 'nb_budget', 'ml_nb_rejected'))])

    def test_missing_pressure_is_reported_separately_from_budget(self):
        record, added, models = self.run_window([(None,), (None,)])
        self.assertEqual((record['outcome'], record['reason']), ('rejected', 'budget'))
        self.assertIn('nb_pressure_unknown', added)
        self.assertIn('ml_nb_rejected', added)
        self.assertNotIn('nb_budget_rejected', added)
        self.assertEqual(models.released[0], 'model_reuse_budget')

    def test_changed_reclaim_at_offer_releases(self):
        before = ('reclaim', 0, 0, 0, 0, 10, 8, 100)
        after = ('reclaim', 0, 0, 0, 0, 10, 8, 101)
        record, added, models = self.run_window([before, before, after], offer=True)
        self.assertEqual((record['outcome'], record['reason']), ('not_offered', 'budget'))
        self.assertEqual(record['releases'], {'budget': 1})
        self.assertIn('nb_pressure_changed', added)
        self.assertNotIn('nb_budget_rejected', added)
        self.assertEqual(models.released, ['model_reuse_budget'])
        self.assertIsNone(models.active)

    def test_ordinary_budget_keeps_its_counter(self):
        record, added, models = self.run_window([(0, 0)] * 3, budget=False)
        self.assertEqual(record['reason'], 'budget')
        self.assertIn('nb_budget_rejected', added)
        self.assertFalse([k for k in added if k.startswith('nb_pressure')])

    def test_real_fallback_samples_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            host = Host(Path(t))
            read = partial(nb.pressure, host.root, host.psi, host.vmstat)
            first = read()
            host.set(max=1)
            record, added, models = self.run_window([first, read()])
        self.assertEqual(record['reason'], 'budget')
        self.assertIn('nb_pressure_changed', added)


if __name__ == '__main__':
    unittest.main()
