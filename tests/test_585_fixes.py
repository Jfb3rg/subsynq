"""Regression cases for interrupted base translations. Synthetic inputs only."""
import io
import itertools
import json
import sqlite3
import unittest
import urllib.error
from unittest.mock import Mock, patch

import gpu_policy
import model_pause
import specialist_translation as st
import test_585_session as fixture
import test_fragment_translation as fragments
import translation_recovery as transport
import translation_resume as storage
import translation_session as session
import worker as w

rows = fixture.rows


class Fixes(unittest.TestCase):
    def setUp(self):
        self.case = fixture.DraftTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()

    def test_empty_joined_answer_is_ignored_and_never_reused(self):
        c = self.case
        c.model = 'translategemma:12b'
        scripted = fragments.JoinedSentenceRowsTests()
        joined = "Don't forget about me."
        call, requests = scripted.script({**scripted.ANSWERS, joined: ''})

        def send(request, **kw):
            body = dict(call(json.loads(request.data)), model=c.model, done=True)
            return io.BytesIO(json.dumps(body).encode())

        c.sender.side_effect = send
        for number in (1, 2, 3):
            c.claim(number)
            if number == 3:
                with c.db:
                    c.db.execute("UPDATE metadata SET value='0' WHERE key IN "
                                 "('translation_resume','translation_recovery')")
            requests.clear()
            translated = c.translate(fragments.ROWS)
            self.assertEqual(len(translated), 4)
            self.assertEqual(translated[2]['sv'], 'glöm inte bort mig.')
            self.assertEqual(len(requests), 1 if number == 2 else 5)
            self.assertTrue(any(joined in req['prompt'] for req in requests))

    def test_refusal_with_locked_cleanup_fences_same_and_next_attempt(self):
        c = self.case
        c.translate(rows())
        handle = c.local.draft_handle
        self.assertTrue(handle.put('a'*64, 'Svar'))
        with (patch.object(storage.Handle, 'discard', side_effect=sqlite3.OperationalError('locked')),
              self.assertRaises(w.SourceQualityError), session.reviewing(w, c.job, 'sv')):
            raise w.SourceQualityError('refused')
        self.assertIsNone(handle.get('a'*64))
        self.assertFalse(handle.put('a'*64, 'Annat'))
        c.claim(2)
        c.translate(rows())
        self.assertEqual(c.sender.call_count, 3)

    def test_old_owner_cannot_remove_successor(self):
        c = self.case
        c.translate(rows())
        old, handle = dict(c.job), c.local.draft_handle
        c.claim(1)
        c.translate(rows())
        current = c.local.draft_handle
        handle.discard()
        c.local.draft_handle = handle
        session.discard(w, old)
        self.assertTrue(current.put('a'*64, 'Svar'))
        c.claim(2)
        c.translate(rows())
        self.assertFalse(c.sender.called)

    def test_crash_after_swedish_publication_preserves_unpublished_english(self):
        c = self.case
        sample = [dict(r, source='Une phrase.', source_language='fr') for r in rows(2)]

        def english():
            with session.base(w, c.job, 'en'):
                st.translate_rows(sample, model=c.model, target_key='en', target_language='English',
                                  identify_language=lambda r: 'fr', call=w.call_ollama, cancelled=lambda: None,
                                  language_basis={r['id']: 'specialist' for r in sample}, context_rows=sample)
                if c.job['id'] == 1:
                    raise SystemExit()

        with self.assertRaises(SystemExit):
            english()
        calls = [x.args for x in w.update_job.call_args_list]
        self.assertEqual([x[2] for x in calls], [98, 99])
        self.assertTrue(all('Svensk text klar' in x[3] for x in calls))
        with c.db as db:
            db.execute("CREATE TABLE subtitle_outputs(job_id,language,state)")
            db.execute("INSERT INTO subtitle_outputs VALUES(1,'sv','published')")
            db.execute("UPDATE subtitle_jobs SET status='completed'")
        session.maintain(w)
        c.claim(2)
        english()
        self.assertFalse(c.sender.called)
        with c.db as db:
            db.execute("INSERT INTO subtitle_outputs VALUES(2,'en','published')")
            db.execute("UPDATE subtitle_jobs SET status='completed'")
        session.maintain(w)
        c.claim(3)
        english()
        self.assertEqual(c.sender.call_count, 2)

    def test_storage_recovers_within_the_same_pass(self):
        c = self.case

        def fail_once(method):
            failures = [True]

            def wrap(*args, **kw):
                if failures:
                    failures.pop()
                    raise sqlite3.OperationalError('database is locked')
                return method(*args, **kw)
            return wrap

        with (patch.object(storage.Store, 'begin', fail_once(storage.Store.begin)),
              patch.object(storage.Handle, 'put', fail_once(storage.Handle.put))):
            c.translate(rows(20))
        self.assertEqual(c.metrics['draft_sv_stored'], 19)
        c.claim(2)
        c.translate(rows(20))
        self.assertEqual(c.sender.call_count, 1)
        c.claim(3)
        with patch.object(storage.Handle, 'get', fail_once(storage.Handle.get)):
            c.translate(rows(20))
        self.assertEqual(c.sender.call_count, 1)

    def test_missing_identity_recomputes_only_provisional_rows(self):
        c = self.case
        c.translate(rows(19))
        c.claim(2)
        c.probe.side_effect = itertools.chain((c.engine, None), itertools.repeat(c.engine))
        self.assertEqual([r['id'] for r in c.translate(rows(19))], list(range(19)))
        self.assertEqual(c.sender.call_count, 16)
        self.assertEqual(c.metrics['draft_sv_hits'], 3)
        self.assertEqual(c.metrics['draft_sv_rows'], 38)

    def test_changed_identity_after_missing_check_stops_before_recomputing(self):
        c = self.case
        c.translate(rows(19))
        c.claim(2)
        c.probe.side_effect = [c.engine, c.engine, c.engine, None, dict(c.engine, digest='c'*64)]
        with self.assertRaisesRegex(RuntimeError, 'Modellidentiteten'):
            c.translate(rows(19))
        self.assertEqual(c.metrics['draft_sv_hits'], 16)
        self.assertFalse(c.sender.called)

    def test_paused_alternative_only_blocks_its_own_rows(self):
        c = self.case
        sample = rows()
        sample[1].update(source_language='fr', source='Bonjour.')
        alternative = Mock()
        original = st.translation_support

        def support(model, source, target):
            result = original(model, source, target)
            if source == 'fr':
                return dict(result, allowed=model == 'other')
            return result

        def check(name):
            if name == 'other':
                raise model_pause.ModelPaused(name=name)

        w.require_text_model.side_effect = check
        with (patch.object(st, 'translation_support', side_effect=support),
              self.assertRaises(st.UnsupportedTranslation) as caught, session.base(w, c.job, 'sv')):
            st.translate_rows(sample, model=c.model, target_key='sv', target_language='Swedish',
                              identify_language=lambda r: r['source_language'], call=w.call_ollama,
                              cancelled=lambda: None, alternatives=[('other', alternative)], context_rows=sample)
        self.assertEqual([r['id'] for r in caught.exception.completed], [0, 2])
        self.assertEqual([r['id'] for r in caught.exception.blocked], [1])
        self.assertEqual(c.sender.call_count, 2)
        alternative.assert_not_called()

    def test_preload_cancellation_is_not_a_placement_failure(self):
        c = self.case
        c.local.device = 'cloud-vast'
        w.TRANSLATE_URL = 'https://invalid/lease/ollama/api/generate'
        with patch.object(gpu_policy, 'require_cloud_gpu', side_effect=w.JobCancelled()), self.assertRaises(w.JobCancelled):
            c.translate(rows(1))
        self.assertNotIn('draft_sv_first', c.metrics)
        c.claim(2)
        with (patch.object(gpu_policy, 'require_cloud_gpu', side_effect=gpu_policy.PlacementError()),
              self.assertRaises(gpu_policy.PlacementError)):
            c.translate(rows(1))
        self.assertEqual(c.metrics['draft_sv_first'], session.settings.FAULTS.index('gpu'))
        self.assertFalse(c.sender.called)

    def test_runner_requires_explicit_termination_and_no_memory_fault(self):
        detail = 'model runner has unexpectedly stopped'
        for status, message, expected in ((500, detail, 'runner'), (502, detail, 'http'),
                                          (500, detail + ' (OOM)', 'http'), (500, 'unexpected EOF', 'http')):
            error = urllib.error.HTTPError('https://invalid/', status, '', {}, None)
            self.assertEqual(transport.classify(error, message), expected)
            error.close()

    def test_locked_english_fence_never_starts_review_or_undoes_swedish(self):
        c = self.case
        with c.db as db:
            db.execute("CREATE TABLE subtitle_outputs(job_id,language,state)")
            db.execute("INSERT INTO subtitle_outputs VALUES(1,'sv','published')")
        with session.base(w, c.job, 'en'):
            pass
        c.db.execute('BEGIN IMMEDIATE')
        try:
            with (patch('local_engine_guard.BUSY_SECONDS', .1),
                  self.assertRaisesRegex(RuntimeError, 'inte kunde spärras'),
                  session.reviewing(w, c.job, 'en')):
                self.fail('review without durable fence')
        finally:
            c.db.rollback()
        with session.reviewing(w, c.job, 'en'):
            pass
        self.assertEqual(c.db.execute('SELECT * FROM subtitle_outputs').fetchall(), [(1, 'sv', 'published')])

    def test_pause_at_alternative_replay_end_is_reported_on_its_own_row(self):
        c = self.case
        sample = rows(2)
        sample[0].update(source_language='fr', source='Bonjour.')
        original = st.translation_support
        paused = False

        def support(model, source, target):
            result = original(model, source, target)
            if source == 'fr':
                return dict(result, allowed=model == 'other')
            return result

        def check(name):
            if name == 'other' and paused:
                raise model_pause.ModelPaused(name=name)

        def probe(url, name, *args, **kw):
            nonlocal paused
            if name == 'other' and c.probe.call_count == 2:
                paused = True
            return dict(c.engine, model=name)

        c.probe.side_effect = probe
        w.require_text_model.side_effect = check
        with (patch.object(st, 'translation_support', side_effect=support),
              patch.object(storage.Handle, 'get', return_value='Hej.'),
              self.assertRaises(st.UnsupportedTranslation) as caught, session.base(w, c.job, 'sv')):
            st.translate_rows(sample, model=c.model, target_key='sv', target_language='Swedish',
                              identify_language=lambda r: r['source_language'], call=w.call_ollama,
                              cancelled=lambda: None, alternatives=[('other', w.call_ollama)], context_rows=sample)
        self.assertEqual([r['id'] for r in caught.exception.completed], [1])
        self.assertEqual([r['id'] for r in caught.exception.blocked], [0])
        self.assertEqual(c.metrics['draft_sv_hits'], 1)
        self.assertFalse(c.sender.called)

    def test_alternative_paused_during_join_cannot_skip_single_checks(self):
        c = self.case
        sample = fragments.ROWS[1:3]
        original = st.translation_support
        paused = False
        alternative = 'translategemma:12b'

        def support(model, source, target):
            return dict(original(model, source, target), allowed=model == alternative)

        def check(name):
            if name == alternative and paused:
                raise model_pause.ModelPaused(name=name)

        def answers(key):
            nonlocal paused
            if read.call_count == 3:
                paused = True
            return ['Glöm inte.', 'glöm inte bort mig.', 'Glöm inte bort mig.'][read.call_count - 1]

        w.require_text_model.side_effect = check
        with (patch.object(st, 'translation_support', side_effect=support),
              patch.object(storage.Handle, 'get', side_effect=answers) as read, session.base(w, c.job, 'sv')):
            result = st.translate_rows(sample, model=c.model, target_key='sv', target_language='Swedish',
                                       identify_language=lambda r: 'en', call=w.call_ollama, cancelled=lambda: None,
                                       alternatives=[(alternative, w.call_ollama)], context_rows=sample)
        self.assertTrue(paused)
        self.assertEqual(result[-1]['sv'], 'glöm inte bort mig.')
        self.assertEqual(c.probe.call_count, 5)
        self.assertEqual(c.metrics['draft_sv_hits'], 2)
        self.assertFalse(c.sender.called)
