import json
import os
import unittest
from unittest.mock import patch, call

import cpu_performance as p
import specialist_translation as st
import test_574_reading as reading
import test_574_review as review
import test_574_pairs as pairs
import worker as w

LIVE = dict(line.split('=') for line in """SUBSYNQ_DEFER_PRIMARY=1
SUBSYNQ_REUSE_UNREAD=reuse
SUBSYNQ_REUSE_SERVICE=both
SUBSYNQ_TEXT_PREFIX=instructions
SUBSYNQ_REVIEW_TRIAL=brief
SUBSYNQ_SHORT_FORM=1
SUBSYNQ_GAP_INDEX=1""".splitlines())
G = 1024**3


class Automatic(unittest.TestCase):
    def test_numeric_only_variants(self):
        self.assertEqual(p.trial_settings(LIVE), dict(trial_schema=1, trial_defer=1, trial_service=1,
            trial_prefix=1, trial_short=1, trial_review=1, trial_gap=1, trial_unread=1))
        self.assertEqual(p.trial_settings(dict.fromkeys(LIVE, '/private')), p.trial_settings({}))
        self.assertEqual(p.trial_settings(dict(SUBSYNQ_REUSE_UNREAD=' SHADOW '))['trial_unread'], 3)

    def test_unknown_data_and_worst_margin(self):
        m = {}
        p.sample_trials(m, {}, 23)
        self.assertEqual(m, {'trial_gap_ms':23})
        p.sample_trials(m, dict(anon=G, file=G, current=2*G, limit=8*G, available=2*G), 110)
        self.assertEqual(m['trial_low_memory'], 0)
        p.sample_trials(m, dict(anon=6*G, file=G, current=8*G-99, limit=8*G), 1030)
        p.sample_trials(m, dict(anon=G, file=2*G, current=3*G, limit=8*G, available=2*G), 900)
        self.assertEqual(m, dict(trial_gap_ms=1030,trial_samples=3,trial_headroom_bytes=99,
                                 trial_low_memory=1,trial_anon_bytes=6*G,trial_file_bytes=2*G))

    def test_per_attempt_in_all_routes(self):
        self.enterContext(patch.object(p,'write'))
        for device in ('cpu', 'cuda', 'amd', 'cloud_cpu', 'cloud_gpu'):
            with patch.dict(os.environ,LIVE), patch.object(p,'memory',return_value=dict(current=G,available=1)):
                meter = p.Meter(None,'test',dict(id=41),1,w.VERSION,device)
                meter.tick()
                import job_performance
                job_performance.validate(meter.data)
                self.assertEqual(meter.a['metrics']['trial_low_memory'],1)
                self.assertEqual(meter.a['metrics']['trial_prefix'],1)
            with patch.dict(os.environ,{},clear=True), patch.object(p,'memory',return_value={}):
                retry = p.Meter(None,'test',dict(id=41),2,w.VERSION,device)
                self.assertEqual(retry.a['metrics']['trial_prefix'],0)
                self.assertNotIn('trial_low_memory', retry.a['metrics'])

    def test_only_dispatched_prefix_counted(self):
        with patch.dict(os.environ,LIVE), patch.object(w,'STANDARD_PIPELINE',False), \
                patch.object(p,'add') as count, patch.object(w,'call_cache_key',return_value=None), \
                patch.object(w,'send_ollama',return_value={'response':'OK'}):
            build = lambda ctx: st.build_request('gemma4:12b','Read it.', 'en','sv',context=ctx)
            first = build('A book.')
            self.assertNotIn('instruction_prefix',json.dumps(first))
            build('A note.')
            w.call_ollama(build(None))
            w.call_ollama(first)
            self.assertEqual(count.call_args_list.count(call('trial_instructions')),1)

    def test_combined_preserves_single_review_and_requires_meaning_evidence(self):
        for evidence in (True,False):
            case = reading.Budget()
            self.addCleanup(case.doCleanups)
            case.setUp()
            case.evidence = evidence
            def answer(req):
                if 'comparisons' in req.get('format',{}).get('properties',{}):
                    sample = json.loads(req['prompt'])['rows']
                    return dict(done_reason='stop',response=json.dumps(review.verdict(sample)))
                return case.reply(req)
            with patch.dict(os.environ,LIVE), patch.object(w,'FOCUSED_REVIEW',True), \
                    patch.object(w,'parallel_workers',return_value=1), patch.object(w,'call_cache_key',return_value=None), \
                    patch.object(w,'release_language_model_before_asr'), patch.object(p,'add') as count, \
                    patch.object(w,'send_ollama',side_effect=answer):
                w.review_light(case.job,case.rows,'once')
                self.assertEqual(count.call_args_list.count(call('trial_brief')),1)
                count.assert_any_call('trial_short_requested',1)
                count.assert_any_call('trial_short_changed',int(evidence))
                self.assertEqual(case.rows[0]['sv']==case.candidate,evidence)
            case.doCleanups()

    def test_comparison_knows_new_version(self):
        case = pairs.Comparison()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.assertEqual(case.make('brief','577/577').check('brief')['reasons'],['diagnostic'])
        series = case.make('baseline','577/577')
        for i in range(3):
            series.edit(i,'B','trial.json',lambda d:d.update(settings=LIVE))
        self.assertEqual(series.check('combined')['reasons'],['coverage','diagnostic'])
        for i in range(3):
            series.edit(i,'B','report.json',lambda d:d['attempts'][0]['metrics'].update(
                deferred_primary=1, unread_reuse_verified=2, trial_instructions=3,
                trial_short_requested=1, trial_brief=1, pair_align_reused=1))
        self.assertEqual(series.check('combined')['reasons'],['diagnostic'])
