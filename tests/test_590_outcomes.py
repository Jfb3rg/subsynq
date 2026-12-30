from unittest.mock import patch

import subtitle_publication as pub
import target_outcome as outcome
from test_580_files import Base, NEW, OLD


class Outcomes(Base):
    def setUp(self):
        super().setUp()
        self.media, self.target = self.video(text=None)
        self.rows = [dict(id=1, source='Test.', sv='Ny.', en='New.')]
        with pub.connection(self.db) as db:
            pub.remember(db,42,self.media,'manual')
        self.job = {'id': 42, 'review_counts': {'sv': dict(state='complete', current=1, planned=1)}}
        self.job['_review_text'] = {'sv': outcome.version(self.rows, 'sv')}

    def write(self, text=NEW):
        outcome.prepare(self.job, self.rows, 'sv', {'blocked': 0})
        pub.publish(self.db, self.job, self.media, 'sv', text, 1, RuntimeError)

    def test_p26_after_swap_no_grade_until_journal_confirms(self):
        with patch.object(pub, '_refresh', side_effect=OSError('crash')), self.assertRaises(OSError):
            self.write()
        self.assertEqual(self.target.read_text(), NEW)
        self.assertNotEqual(self.job['target_outcomes']['sv']['phase'], 'verified')
        with pub.connection(self.db) as db:
            self.assertFalse(outcome.current(db, 42))
        pub.reconcile(self.db)
        with pub.connection(self.db) as db:
            self.assertEqual(outcome.current(db, 42)['sv']['grade'], 'approved')

    def test_p26_stale_report_writer_cannot_acknowledge_newer_receipt(self):
        self.write()
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_intents SET origin='restart',approved_path=?,approved_sha=? WHERE job_id=42", (str(self.target),pub.digest(self.target)))
        self.write(OLD)
        pub.report_result(self.db, 42, 'sv', attempt=1)
        with pub.connection(self.db) as db:
            self.assertEqual(pub.results(db, 42)['sv']['report'], 'pending')

    def test_p34_protect_verified_and_invalidate_replaced_file(self):
        self.write()
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_intents SET origin='restart',approved_path=?,approved_sha=? WHERE job_id=42", (str(self.target),pub.digest(self.target)))
        self.assertEqual(self.job['target_outcomes']['sv']['phase'], 'verified')
        self.job['review_counts']['sv']['state'] = 'off'
        with self.assertRaises(ValueError):
            self.write(OLD)
        self.assertEqual(self.target.read_text(), NEW)
        self.target.write_text(OLD)
        with pub.connection(self.db) as db:
            self.assertEqual(outcome.current(db,42)['sv']['grade'], 'unrated')

    def test_p34_language_review_evidence_and_unfinished_speech(self):
        def grade(key='sv', blocked=0):
            return outcome.prepare(self.job, self.rows, key, {'blocked':blocked})['grade']
        self.assertEqual(grade(), 'approved')
        self.assertEqual(grade('en'), 'uncertain')
        self.assertEqual(grade('en', 1), 'rejected')
        self.job['speech_coverage']={'sv':{'gaps':[{'reason':'unknown'}]}}
        self.assertEqual(grade(), 'uncertain')
        self.job.pop('speech_coverage')
        self.rows[0]['sv']='Bytt.'
        self.assertEqual(grade(), 'uncertain')
        self.job['review_counts']['sv']['state']='off'
        self.assertEqual(grade(), 'unrated')

    def test_p34_uncertain_serialized_facts_veto_approval(self):
        for reason in ('unsupported', 'unverified', 'unmapped', 'uncertain'):
            with self.subTest(reason=reason):
                check = dict(blocked=0, facts={reason: {'unknown': 1}})
                result = outcome.prepare(self.job, self.rows, 'sv', check)
                self.assertEqual(result['grade'], 'uncertain')
                self.assertIn('meaning', result['reasons'])

    def test_p34_queue_report_and_library_follow_the_same_receipt(self):
        import json
        import doubtful_report
        import extra_details
        self.db.rename(self.base / 'subsynq.db')
        self.db = self.base / 'subsynq.db'
        self.write()
        path = doubtful_report.report_path(self.base, 42)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(review_counts=self.job['review_counts'], rows=[], job_id=42,
            media_name=self.media.name, target_outcomes=self.job['target_outcomes'])))
        stat = self.media.stat()
        item = dict(ai_sv_exists=True, ai_sv_path=str(self.target), name=self.media.name,
                    size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        summary = dict(id=42, status='completed', output_path=str(self.target),
                       media_size_bytes=stat.st_size, media_mtime_ns=stat.st_mtime_ns)
        for grade, label in [('approved', 'Godkänd'), ('unrated', 'Ej bedömd')]:
            report = doubtful_report.load_report(self.base, 42)
            self.assertIn(label, doubtful_report.queue_review(self.base, 42, 'sv'))
            self.assertIn(label, doubtful_report.review_section(report, 'sv'))
            self.assertEqual(extra_details.review(self.base, item, summary), grade)
            self.target.write_text(OLD)

    def test_p34_report_can_record_a_stop_but_never_certify_the_file(self):
        import json
        import doubtful_report
        path = doubtful_report.report_path(self.base, 42)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(review_counts={}, target_outcomes={
            'sv': dict(grade='rejected'), 'en': dict(grade='approved')}, rows=[])))
        report = doubtful_report.load_report(self.base, 42)
        for display in (doubtful_report.queue_review(self.base, 42, 'sv'),
                        doubtful_report.review_section(report, 'sv')):
            self.assertIn('SV · Stoppad', display)
            self.assertNotIn('Godkänd', display)

    def test_p14_report_separates_review_and_file(self):
        import doubtful_report
        data = dict(review_decisions={'sv': dict(
            ledger=dict(total=5, outcomes=dict(adopted=3, kept=2), file=dict(verified=1, unverified=2)),
            repair_batch=dict(requests=4, retries=1))})
        for lang, labels in [('sv', ['5 förslag', '3 antagna', '1 verifierade i fil', '4 anrop']),
                             ('en', ['5 proposals', '3 adopted', '1 verified in file', '4 requests'])]:
            html = doubtful_report.review_section(data, lang)
            for label in labels:
                self.assertIn(label, html)

    def test_p30_report_shows_open_meaning_checks_and_blocked_cue(self):
        import doubtful_report
        data = dict(export_checks={
            'sv': dict(facts=dict(uncertain=dict(side=1), unsupported=dict(unknown=3))),
            'en': dict(blocked=1, reason='fact_contradiction',
                       conflicts=[dict(cue=14, fact='participant', reason='<test>')])})
        html = doubtful_report.review_section(data, 'sv')
        self.assertIn('osäker betydelse · 1', html)
        self.assertIn('språkstöd saknas · 3', html)
        self.assertIn('Motsäger källan · SRT 14', html)
        self.assertNotIn('<test>', html)

    def test_p34_incomplete_inner_language_or_untimed_speech_remains_uncertain(self):
        for plan in ({'untimed_words': [{'text': 'one'}]},
                     {'forced_language': {'skipped': 1}},
                     {'forced_language': {'unavailable': 'model_paused'}},
                     {'forced_language': {'unconfirmed': 1}}):
            with self.subTest(plan=plan):
                result = outcome.prepare(dict(self.job, language_reader_plan=plan), self.rows, 'sv', {'blocked': 0})
                self.assertEqual(result['grade'], 'uncertain')
        checked = dict(self.job, language_reader_plan={'forced_language': {'checked': 1, 'confirmed': 1}})
        self.assertEqual(outcome.prepare(checked, self.rows, 'sv', {'blocked': 0})['grade'], 'approved')

    def test_p34_audio_report_carries_counts_and_only_public_labels(self):
        import json
        import worker
        import doubtful_report
        plan = dict(untimed_words=[{'text': 'not disclosed'}],
                    forced_language=dict(checked=3, confirmed=1, unconfirmed=1, conflict=1, skipped=2,
                                         replaced=[{'text': 'not disclosed'}]),
                    residual_speech=dict(statuses={'witness_window_edge': 1, 'witness_outside_gap': 2},
                                         parts=[dict(possible=6, selected=3, remaining=3, remaining_seconds=1.5)]))
        with patch.object(worker, 'DOUBTFUL_REPORTS', self.root):
            worker.save_doubtful_report(dict(self.job, language_reader_plan=plan), self.media, [])
        raw = (self.root / 'job-42.json').read_text()
        self.assertNotIn('not disclosed', raw)
        report = json.loads(raw)
        sv = doubtful_report.review_section(report, 'sv')
        en = doubtful_report.review_section(report, 'en')
        for label in ('Ord utan uppmätt längd 1', 'språkkonflikter 1', 'utanför luckan 2',
                      'vid fönstergränsen 1', '3/6', '1,5 s'):
            self.assertIn(label, sv)
        for label in ('Words without measured duration 1', 'language conflicts 1', 'outside gap 2',
                      'at window boundary 1', '3/6', '1.5 s'):
            self.assertIn(label, en)


class BoundaryEvidence(Base):
    def test_p31_continuation_across_a_pause_needs_both_clauses(self):
        import target_repeats
        left = dict(id=1, start=1., end=5., source='We stood by the', sv='Vi stod vid floden', source_language='en')
        right = dict(id=2, start=7., end=10., source='river near town', sv='floden nära stan', source_language='en')
        self.assertEqual(len(target_repeats.findings([left, right])), 1)
        for changes in (dict(source='River near town'), dict(sv='Floden nära stan'), dict(speaker='B'),
                        dict(source_language='de'), dict(start=9.5)):
            self.assertFalse(target_repeats.findings([dict(left, speaker='A'), dict(right, **changes)]))
        self.assertFalse(target_repeats.findings([dict(left, reading_time_source_end=3.), right]))

    def test_p34_proved_remount_and_later_stopped_attempt(self):
        import json
        import extra_details
        self.db.rename(self.base / 'subsynq.db')
        self.db = self.base / 'subsynq.db'
        media, target = self.video(text=None)
        with pub.connection(self.db) as db:
            pub.remember(db, 42, media, 'manual')
        pub.publish(self.db, dict(id=42, target_outcomes={'sv': dict(grade='approved', phase='computed')}),
                    media, 'sv', NEW, 1, RuntimeError)
        moved = json.loads(pub.video_id(media))
        moved[:2] = [-1, -2]
        with patch.object(pub, 'video_id', return_value=json.dumps(moved)):
            self.assertEqual(outcome.lookup(self.base, 42)['sv']['grade'], 'approved')
            state = extra_details.review(self.base, dict(ai_sv_exists=True, ai_sv_path=str(target)),
                                         dict(status='quality_failed', id=43))
            self.assertEqual(state, 'approved')
            target.write_text(OLD)
            self.assertEqual(outcome.lookup(self.base, 42)['sv']['grade'], 'unrated')

    def test_p34_target_warning_does_not_spread_to_other_languages(self):
        import worker
        rows = [dict(id=1, source='Test', sv='Prov', en='Test', start=0., end=2.)]
        job = dict(id=1, doubtful_rows=[dict(rows[0], reason='translation')])
        with patch.object(worker, 'write_srt'):
            _, issues = worker.write_primary(job, self.base, rows)
        self.assertEqual(len(issues), 1)
        self.assertEqual(job['_source_doubts'], 0)

    def test_p26_reverted_wording_reopens_warning_in_the_final_report(self):
        import worker
        from review_recovery import remember
        from test_590_meaning_export import row
        before = [row(1, 1., 4., "I don't know him.", 'Jag känner inte honom.')]
        after = [dict(before[0], sv='Jag känner honom.')]
        job = dict(id=42, execution_device='cpu', reading_context=dict(duration=30.), review_counts={'sv': {}},
                   review_findings={'sv': []})
        flag = dict(id=1, category='grammar', reason='syntax', target_quote='honom')
        remember(job, before, after, 'sv', {1}, [dict(flags=[flag])])
        media, target = self.video(text=None)
        with pub.connection(self.db) as db:
            pub.remember(db, 42, media, 'manual')
        with patch.object(worker, 'DATABASE', self.db), patch.object(worker, 'update_job'), \
                patch.object(worker, 'STANDARD_PIPELINE', True):
            output, issues = worker.write_primary(job, media, after)
        self.assertEqual(output.read_text(), '1\n00:00:01,000 --> 00:00:04,000\nJag känner inte honom.\n')
        self.assertEqual([r['id'] for r in issues], [1])
        self.assertEqual(job['target_outcomes']['sv']['grade'], 'uncertain')
