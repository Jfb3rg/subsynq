import test_check560 as fx
from test_check560 import gate


class Comparison(fx.Base):
    def make(self,trial='align',pair='573/573'):
        s = self.series(pair)
        a = dict.fromkeys((k for k,_ in gate.EXPERIMENTS.values()),'0')
        b = a.copy()
        if trial in gate.EXPERIMENTS:
            k,v = gate.EXPERIMENTS[trial]
            b[k] = v
        meta = dict(dict.fromkeys(gate.LOCK,'fixed'),other_settings_sha256=fx.SHA,
                    decode_samples=4,verified_starts=True,memory_observed=True,origin='isolated_model',
                    engine_log_verified=True,answer_margin=64,context=8192,batch=1024)
        counts = dict(engine_measured=7,input_confirmed=7)
        s.make(a,b,metrics=(counts,dict(counts,pair_align_reused=1)),
            meta=(dict(meta,decision_ms=700,starts=2,computed_tokens=400),
                  dict(meta,decision_ms=560,starts=1,computed_tokens=340)))
        for i in range(3):
            for side in 'AB':
                s.edit(i,side,'quality.json',lambda d:d.update(speakers=[0],votes=[3],checks=[True]))
        return s

    def test_allowed(self):
        for trial in ('align','prefix','defer'):
            self.assertTrue(self.make(trial).check(trial)['passed'])

    def test_diagnostics(self):
        for trial,pair in (('baseline','572/573'),('shadow','573/573')):
            self.assertIn('diagnostic',self.make(trial,pair).check(trial)['reasons'])

    def test_mismatch_and_simulation(self):
        for field in ('route','reader_revision','batch','cache'):
            s = self.make()
            s.edit(1,'B','trial.json',lambda d:d.update({field:'cold' if field=='cache' else 'changed'}))
            self.invalid('unmatched',s,'align')
        s = self.make()
        s.edit(1,'B','trial.json',lambda d:d.update(origin='simulation',starts=2))
        s.edit(0,'A','quality.json',lambda d:d.update(speakers=[1]))
        self.assertEqual(set(s.check('align')['reasons']),{'starts','simulation','quality'})

    def test_stop_does_not_prove_srt_performance(self):
        s = self.make('prefix')
        for i in range(3):
            for side in 'AB':
                s.edit(i,side,'quality.json',lambda d:d.update(stop_reason='source',previous_srt_sha256=fx.SHA,final_srt_sha256=fx.SHA))
                def stop(report):
                    a=report['attempts'][0]
                    a.update(outcome='quality_failed')
                    a['metrics'].pop('srt_ms')
                s.edit(i,side,'report.json',stop)
                (s.folders[i]/side/'output.srt').unlink()
        self.assertIn('stopped',s.check('prefix')['reasons'])
