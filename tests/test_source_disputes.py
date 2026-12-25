import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from source_disputes import prior_disputes
import worker


class SourceDisputeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.database = self.root / 'jobs.db'
        self.media = '/extra/trailer.mp4'
        self.cue = {'id': 8, 'start': 26.42, 'end': 27.18, 'source': '¡intentando devolver!'}
        self.current = {'id': 7108, 'media_path': self.media, 'language_map': {'audio_sha256': 'a' * 64}}
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE subtitle_jobs (id INTEGER, media_path TEXT, status TEXT)')

    def record(self, row, alternative, decision='annan ordmängd'):
        return {
            'id': row['id'], 'start': row['start'], 'end': row['end'], 'current': row['source'],
            'vote': {'agreement': 1.0, 'candidate': alternative, 'decision': decision},
            'second_reader': {'name': 'whisper-large-v2', 'text': alternative},
            'qwen_reader': {'name': 'qwen3-asr', 'text': alternative.lower()},
        }

    def confirmed(self):
        from source_units import digest
        record = self.record(self.cue, self.cue['source'])
        record['vote'].update(status='confirmed', confirmed=True, source_hash=digest(self.cue['source']),
                              verified_support=dict(mode='verified',would_apply=True))
        return record

    def save(self, ident, rows, records=(), *, digest='a'*64, status='completed'):
        previous = {'job_id': ident, 'media_path': self.media, 'language_map': {'audio_sha256': digest},
                    'rows': rows, 'source_reread': {'readings': list(records)}}
        (self.root / f'job-{ident}.json').write_text(json.dumps(previous), encoding='utf-8')
        with sqlite3.connect(self.database) as db:
            db.execute('INSERT INTO subtitle_jobs VALUES (?, ?, ?)', (ident, self.media, status))

    def previous(self, rows=None):
        return prior_disputes(self.current, [self.cue] if rows is None else rows, self.media, self.database, self.root)

    def test_exact_dispute_survives_a_silent_intervening_review_and_renumbering(self):
        old = {**self.cue, 'id': 9, 'source_unclear': True}
        self.save(7104, [old], [self.record(old, '¡Están entrando de golpe!')])
        self.save(7106, [self.cue])
        self.assertEqual(self.previous(), {8: 7104})
        others = {'source': 'Están entrando de golpe', 'start': 26.43, 'end': 27.19}
        for field, value in others.items():
            with self.subTest(field=field):
                self.assertEqual(self.previous([{**self.cue, field: value}]), {})
        self.current['language_map']['audio_sha256'] = 'b' * 64
        self.assertEqual(self.previous(), {})

    def test_text_flags_and_unfinished_jobs_are_not_acoustic_evidence(self):
        row = {**self.cue, 'source_unclear': True}
        self.save(7102, [row])
        record = self.record(row, 'Están entrando de golpe')
        self.save(7104, [row], [record], status='failed')
        record['qwen_reader']['text'] = 'Algo diferente'
        self.save(7105, [row], [record])
        self.assertEqual(self.previous(), {})

    def test_explicit_acoustic_disagreement_survives_without_a_shared_alternative(self):
        old = {**self.cue, 'id': 9, 'source_unclear': True}
        record = self.record(old, 'Están entrando de golpe', 'läsarna hörde olika ord')
        record['vote'].pop('agreement')
        record['vote'].pop('candidate')
        record['qwen_reader']['text'] = 'Algo diferente'
        self.save(7104, [old], [record])
        self.save(7106, [self.cue])
        self.assertEqual(self.previous(), {8: 7104})
        legacy = self.record(self.cue, self.cue['source'], 'läsningen stämmer med nuvarande text')
        with patch.dict(self.current, {'reread_rows': [legacy]}):
            self.assertEqual(self.previous(), {8: 7104})
        confirmed = self.confirmed()
        with patch.dict(self.current, {'reread_rows': [confirmed]}):
            self.assertEqual(self.previous(), {})

    def test_a_current_or_intervening_acoustic_confirmation_clears_the_dispute(self):
        old = {**self.cue, 'id': 9, 'source_unclear': True}
        self.save(7104, [old], [self.record(old, 'Están entrando de golpe')])
        legacy = self.record(self.cue, self.cue['source'], 'läsningen stämmer med nuvarande text')
        with patch.dict(self.current, {'reread_rows': [legacy]}):
            self.assertEqual(self.previous(), {8: 7104})
        confirmed = self.confirmed()
        with patch.dict(self.current, {'reread_rows': [confirmed]}):
            self.assertEqual(self.previous(), {})
        self.save(7106, [self.cue], [confirmed])
        self.assertEqual(self.previous(), {})

    def test_final_report_explains_the_past_dispute_with_or_without_a_new_flag(self):
        row = {**self.cue, 'sv': 'Försöker återvända!'}
        job = {'prior_source_disputes': {8: 7104}}
        with patch.object(worker, 'STANDARD_PIPELINE', True):
            first = worker.collect_doubtful_rows(job, [row])
            job['doubtful_rows'] = [{**row, 'reason': 'Ny granskningsanmärkning.'}]
            second = worker.collect_doubtful_rows(job, [row])
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]['source_dispute_job_id'], 7104)
        self.assertIn('jobb 7104', first[0]['reason'])
        self.assertEqual(first[0]['sv'], row['sv'])
        self.assertEqual(len(second), 1)
        self.assertIn('Ny granskningsanmärkning.', second[0]['reason'])
        self.assertIn('jobb 7104', second[0]['reason'])
