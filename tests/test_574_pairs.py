import test_check560 as fx
from test_check560 import gate


class Comparison(fx.Base):
    def make(self,trial='gap_index',pair='574/574'):
        s = self.series(pair)
        a = dict.fromkeys((k for k,_ in gate.EXPERIMENTS_574.values()),'0')
        b = a.copy()
        if pair == '573/574':
            a = dict.fromkeys((k for k,_ in gate.EXPERIMENTS.values()),'0')
        if trial in gate.EXPERIMENTS_574:
            k,v = gate.EXPERIMENTS_574[trial]
            b[k] = v
        meta = dict(dict.fromkeys(gate.LOCK,'fixed'),other_settings_sha256=fx.SHA,
                    decode_samples=4,verified_starts=True,memory_observed=True,origin='isolated_model',
                    engine_log_verified=True,answer_margin=64,context=8192,batch=1024)
        counts = dict(engine_measured=7,input_confirmed=7)
        s.make(a,b,metrics=(counts,dict(counts,gap_index_hits=2)),
            meta=(dict(meta,decision_ms=700,starts=2,computed_tokens=400),
                  dict(meta,decision_ms=560,starts=1,computed_tokens=340)))
        for i in range(3):
            for side in 'AB':
                s.edit(i,side,'quality.json',lambda d:d.update(speakers=[0],votes=[3],checks=[True]))
        return s

    def test_diagnostics_do_not_approve_new_model_questions(self):
        for trial in ('source','brief','short_form'):
            self.assertEqual(self.make(trial).check(trial)['reasons'], ['diagnostic'])

    def test_baseline_reports_differences_by_field(self):
        s = self.make('baseline','573/574')
        s.edit(1,'B','quality.json',lambda d:d.update(speakers=[1]))
        self.assertEqual(s.check('baseline')['differences'], {'speakers':1})

    def test_index_requires_a_real_hit(self):
        s = self.make()
        self.assertTrue(s.check('gap_index')['passed'])
        s.edit(1,'B','report.json',lambda r:r['attempts'][0]['metrics'].update(gap_index_hits=0))
        self.assertIn('reuse',s.check('gap_index')['reasons'])
