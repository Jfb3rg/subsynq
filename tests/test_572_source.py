from copy import deepcopy
import hashlib
import tempfile
from pathlib import Path
import cpu_performance as performance
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import language_readers
import specialist_reread
import model_response
from meaning_guard import meaning_change
from source_units import comparison, digest, spans
from source_vote import vote_substitution
import worker


ROUTES = ('cpu', 'nvidia-cuda', 'cloud-vast')


def sample(text, language='zh', key=0, pieces=None):
    pieces = list(text) if pieces is None else pieces
    words = [dict(text=t, start=i*.1, end=(i+1)*.1) for i,t in enumerate(pieces)]
    return dict(id=key, source=text, source_language=language, source_reader=language_readers.READERS[language]['id'],
                start=0., end=words[-1]['end'], asr_words=words, asr_source_sha256=digest(text), speaker=0)


def replies(row, route, candidate=None):
    sha = hashlib.sha256(b'synthetic clip').hexdigest()
    def response(name, model, role):
        identity = dict(schema=model_response.SCHEMA, status='valid', audio_sha256=sha, model=model, role=role,
                        device=model_response.expected_device(route), language=row['source_language'])
        return dict(text=candidate or row['source'], name=name, language=row['source_language'],
                    validation=identity, clip_sha256=sha)
    return dict(id=row['id'], current=row['source'], reader=row['source_reader'], native_rows=[deepcopy(row)],
                speaker=0, start=row['start'], end=row['end'],
                readings=[dict(name=row['source_reader'], text=row['source'])],
                second_reader=response('whisper-large-v2','large-v2','clip'),
                qwen_reader=response('qwen3-asr','qwen3-asr','qwen-identify'))


def apply(row, record, route='cpu'):
    service = SimpleNamespace(SOURCE_VOTE_ENABLED=True, SECOND_READER_ENABLED=True,
                              MODEL_JOB=SimpleNamespace(device=route))
    return specialist_reread.apply_vote(service, {}, [row], row, record)


class TimedUnits(unittest.TestCase):
    def test_exact_unspaced_text_and_rejected_whole_sentence_edit(self):
        for route in ROUTES:
            for n, text in ((8, '明天早上我们出发'), (11, '今天下午我们一起去公园')):
                with self.subTest(route=route, n=n):
                    row = sample(text)
                    self.assertEqual(len(row['asr_words']), n)
                    row['asr_words'][0]['end'] = 0.
                    record = replies(row, route)
                    self.assertFalse(apply(row, record, route))
                    self.assertEqual(worker.rows_confirmed_by_three_readers([row],[record]), {0})
                    before = deepcopy(row)
                    record = replies(row, route, text[:-1]+'春')
                    self.assertFalse(apply(row, record, route))
                    self.assertTrue(record['vote']['report_only'])
                    self.assertEqual(row, before)
                    self.assertEqual(worker.rows_confirmed_by_three_readers([row],[record]), set())

    def test_equal_but_unverified_is_not_an_acoustic_confirmation(self):
        for change in ('audio','identity','both_wrong','speaker','language','stale','timing','failed','empty','duplicate','interval','track'):
            row = sample('明天早上我们出发')
            r = replies(row, 'cpu')
            if change == 'interval':
                part = r['native_rows'][0]
                part.update(start=10., end=11.)
                for w in part['asr_words']:
                    w.update(start=w['start']+10, end=w['end']+10)
            if change == 'track': r['audio_stream'] = 1
            if change == 'audio': r['second_reader']['validation']['audio_sha256'] = '2'*64
            if change == 'identity': r['second_reader'].pop('validation')
            if change == 'both_wrong':
                for role in ('second_reader','qwen_reader'):
                    r[role]['validation']['audio_sha256'] = '2'*64
            if change == 'speaker': r['native_rows'][0]['speaker'] = 2
            if change == 'language': r['qwen_reader']['language'] = 'es'
            if change == 'stale': r['current'] += '字'
            if change == 'timing': row['asr_words'][2]['end'] = float('nan')
            if change == 'failed': r['error'] = 'synthetic'
            if change == 'empty': r['native_rows'] = []
            self.assertFalse(apply(row,r))
            records = [r,r] if change == 'duplicate' else [r]
            self.assertFalse(worker.rows_confirmed_by_three_readers([row],records), change)

    def test_catalogue_with_actual_scripts_and_missing_family_support(self):
        texts = dict(en='We are ready', sv='Vi är redo', no='Vi er klare', nn='Vi er klare', fr='Nous sommes prêts',
                     it='Siamo pronti', de='Wir sind bereit', es='Estamos listos', ja='準備ができました',
                     da='Vi er klar', ru='Мы готовы', hi='हम तैयार हैं', zh='我们已经准备好了',
                     yue='我哋準備好喇', ta='நாங்கள் தயார்')
        self.assertEqual(set(texts), set(language_readers.READERS))
        for route in ROUTES:
            for lang,text in texts.items():
                with self.subTest(route=route, lang=lang):
                    row = sample(text, lang, pieces=text.split() if ' ' in text else list(text))
                    record = replies(row, route)
                    self.assertFalse(apply(row,record,route))
                    self.assertEqual(bool(worker.rows_confirmed_by_three_readers([row],[record])),
                                     record['vote']['verified_support']['would_apply'])

    def test_exact_offsets_and_stale_or_partial_pieces(self):
        text = 'We  recieved the letter.'
        row = sample(text, 'en', pieces=text.split())
        r = replies(row,'cpu','We received the letter.')
        self.assertTrue(apply(row,r))
        self.assertEqual(row['source'],'We  received the letter.')
        self.assertTrue(language_readers.offsets_hold(row))
        self.assertFalse(worker.rows_confirmed_by_three_readers([row],[r]))
        row['asr_words'][0]['source_start'] = 2
        self.assertIsNone(spans(row))
        for pieces in [['We','re','cieved','the','letter.'], ['We','received','the','letter.']]:
            row = sample(text, 'en', pieces=pieces)
            r = replies(row,'cpu','We received the letter.')
            self.assertFalse(apply(row,r))
            self.assertEqual(row['source'], text)

    def test_explicit_word_boundaries_can_support_an_edit_without_letter_case(self):
        for route in ROUTES:
            for mode in ('words', 'old_reading', 'characters', 'no_spaces', 'split_witness', 'letter_times'):
                old, new = '明天 早尚 出发', '明天 早上 出发'
                if mode == 'letter_times':
                    old, new = '明 天 早 尚 出 发', '明 天 早 上 出 发'
                row = sample(old, pieces=old.split())
                record = replies(row, route, new)
                if mode != 'old_reading':
                    parts = list(new.replace(' ', '')) if mode == 'characters' else new.split()
                    record['native_rows'] = [sample(new, pieces=parts)]
                    record['readings'][0]['text'] = new
                if mode == 'no_spaces':
                    record['second_reader']['text'] = new.replace(' ', '')
                if mode == 'split_witness':
                    record['qwen_reader']['text'] = '明天 早 上 出发'
                with self.subTest(route=route, mode=mode):
                    self.assertEqual(apply(row, record, route), mode == 'words', record['vote'])
                    self.assertEqual(row['source'], new if mode == 'words' else old)

    def test_normalization_and_guards(self):
        self.assertEqual(comparison('Café!'),comparison('Cafe\u0301'))
        self.assertEqual(comparison('私は 元気です'),comparison('私は元気です'))
        for a,b in [('वे आए','वो आए'),('தினம்','தனம்'),('a b','ab'),('-$15','$15'),('3,5','35')]:
            self.assertNotEqual(comparison(a),comparison(b))
        for a,b,conflict in [('我能去','我不去','negation'),('Pay -$15','Pay $15','number')]:
            self.assertIn(conflict,meaning_change(a,b))
            proposed, vote = vote_substitution(a,[dict(name=name,text=b) for name in ('v2','qwen')])
            self.assertIsNone(proposed)
            self.assertIn(conflict,vote['meaning_conflict'])


class SourceDecision(unittest.TestCase):
    def run_decision(self, count, verified, tail=False):
        rows = [sample('明天早上我们出发', key=i) for i in range(count)]
        job = dict(id=-572)
        def reread(job, rows, flags):
            result = job['reread_rows'] = []
            for key in flags:
                record = replies(rows[key], 'cpu')
                if key >= verified:
                    record['qwen_reader'].pop('validation')
                apply(rows[key], record)
                result.append(record)
            return []
        answer = dict(done=True,model=worker.REVIEW_MODEL_NAME,done_reason='stop',response=json.dumps(dict(bad_ids=[0,1],language_mismatch=False,reason='test')))
        send = Mock(side_effect=lambda *a, **k: (performance.service_attempt(), answer)[1])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        meter = performance.Meter(Path(tmp.name)/'job.json', 'test', {'id': 572}, 1, '0.8.572', 'cpu')
        tails = [dict(id=0,before=rows[0]['source'],unclear=True)] if tail else []
        with patch.object(performance, '_active', meter), patch.multiple(worker, STANDARD_PIPELINE=True, MODEL_JOB=SimpleNamespace(job_id=-572, device='cpu', phase='source_review'),
                _CALL_CACHE={}, check_cancelled=Mock(), review_paused=Mock(return_value=False), update_job=Mock(),
                require_active_model=Mock(), send_ollama=send, reread_flagged_rows=reread), \
                patch('cue_tails.verify',return_value=tails):
            try:
                result = worker.assess_source_with_reread(job, rows, use_filename_hint=False)
            except worker.BrokenSourceRows:
                result = 'rejected'
        self.assertEqual(send.call_count,1)
        self.assertEqual(meter.a['metrics']['op_review_calls'], 1)
        self.assertEqual(meter.a['metrics']['op_review_cache'], 1)
        self.assertEqual(sum(f.get('cache_hit',False) for f in job['source_audit_findings']),2)
        return result,job['source_reread']

    def test_verified_evidence_before_fraction_and_no_clearance_of_independent_tail(self):
        for count, verified, tail, expected in ((4,0,False,'rejected'), (4,1,False,[1]), (4,2,False,[]),
                                                (4,2,True,[0]), (6,0,False,[0,1]),(5,0,False,'rejected')):
            with self.subTest(count=count,verified=verified,tail=tail):
                result, summary = self.run_decision(count,verified,tail)
                self.assertEqual(result, expected)
                self.assertEqual(summary['confirmed_by_three_readers'],list(range(verified)))
                self.assertEqual(summary['still_unclear'],[0,1] if expected=='rejected' else expected)


class PrimaryWindows(unittest.TestCase):
    def test_primary_and_unread_use_same_decisions_and_keep_disputes(self):
        from test_572_boundaries import LEFT, LEFT_REGION, unit, proposal
        from speech_inventory import primary_boundaries
        for language in ('en', 'de'):
            p = proposal('a', LEFT, LEFT_REGION)
            rows = list(p['rows'])
            plan = dict(windows=[LEFT_REGION])
            records = [dict(LEFT_REGION, status='timed', timed_reading=LEFT, rows=p['rows'])]
            primary_boundaries(worker, records, rows, plan, dict(units=[unit(10., 20., language)]))
            self.assertEqual(rows[0]['source'], 'home' if language == 'de' else 'we will go home')
            rows[0]['id'] = 0
            findings = worker.boundary_findings(dict(language_reader_plan=plan), rows)
            self.assertEqual([f['id'] for f in findings], [0] if language == 'de' else [])

    def test_clip_is_scoped_to_its_audio_interval_track_and_text(self):
        row = sample('We agree', 'en', pieces=['We','agree'])
        job = dict(id=1, audio_stream=0, media_path='synthetic.wav')
        with tempfile.TemporaryDirectory() as folder:
            def extract(args, **kw):
                Path(args[-1]).write_bytes(b'clip')
            with patch('specialist_reread.subprocess.run', side_effect=extract) as calls:
                first = specialist_reread._clip(worker, job, row, folder)
                self.assertEqual(first, specialist_reread._clip(worker, job, row, folder))
                for j,r in [(job,dict(row,start=.01)), (job,dict(row,source='We can')),
                            (dict(job,audio_stream=1), row)]:
                    self.assertNotEqual(first, specialist_reread._clip(worker, j, r, folder))
                self.assertEqual(calls.call_count,4)
