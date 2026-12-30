import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import source_disputes as disputes
from source_units import digest
import worker

TEXT = 'one two three four'


class Disputes(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.database = self.root / 'jobs.db'
        self.media = '/extra/synthetic.mp4'
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE subtitle_jobs (id INTEGER, media_path TEXT, status TEXT)')
        self.job = dict(id=20, media_path=self.media, audio_stream=1, language_map=dict(audio_sha256='a'*64))
        self.row = dict(id=3, start=10., end=12., source=TEXT, speaker=0)

    def record(self, row, heard='one two tree four', **extra):
        return dict(id=row['id'], start=row['start'], end=row['end'], current=row['source'], speaker=row.get('speaker'),
                    vote=dict(agreement=1.0, candidate=heard, decision='x'),
                    second_reader=dict(name='whisper-large-v2', text=heard), qwen_reader=dict(name='qwen3-asr', text=heard), **extra)

    def previous(self, rows=None, ident=10, stream=1, records=None):
        rows = rows or [{**self.row, 'source_unclear': True}]
        records = records if records is not None else [self.record(r) for r in rows if r.get('source_unclear')]
        (self.root / f'job-{ident}.json').write_text(json.dumps(dict(
            job_id=ident, media_path=self.media, audio_stream=stream, language_map=dict(audio_sha256='a'*64), rows=rows,
            source_reread=dict(readings=records))), encoding='utf-8')
        with sqlite3.connect(self.database) as db:
            db.execute('INSERT INTO subtitle_jobs VALUES (?,?,?)', (ident, self.media, 'completed'))

    def find(self, rows, keep=False):
        if not keep:
            self.job.pop('source_dispute_links', None)
        found = disputes.settle(self.job, rows, self.media, self.database, self.root)
        self.job['prior_source_disputes'] = found
        return found

    def parts(self, padded=0.):
        return [dict(id=3, start=10., end=10.9, source='one two', speaker=0),
                dict(id=4, start=11., end=12.+padded, source='three four', speaker=0,
                     **(dict(reading_time_source_end=12.) if padded else {}))]

    def report(self, rows):
        with patch.object(worker, 'STANDARD_PIPELINE', True):
            return worker.collect_doubtful_rows(self.job, [{'sv': 'text', **r} for r in rows])

    def test_longer_reading_time_keeps_the_dispute(self):
        self.previous()
        self.assertEqual(self.find([{**self.row, 'end': 13.4, 'reading_time_source_end': 12.}]), {3: 10})
        self.assertEqual(self.find([{**self.row, 'end': 13.4}]), {})

    def test_split_and_padded_row_is_listed_once_with_every_screen(self):
        self.previous()
        for unclear in (False, True):
            with self.subTest(unclear=unclear):
                rows = [{**r, **({'source_unclear': True} if unclear else {})} for r in self.parts(1.)]
                self.assertEqual(self.find(rows), {3: 10, 4: 10})
                entries = [e for e in self.report(rows) if e.get('source_dispute_job_id')]
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]['source_dispute_rows'], [3, 4])
                self.assertEqual(len(self.report(rows)), 1)
                disputes.mark_cues(self.job, 'sv', [(1,), (3,), (3, 4), (4,), (5,)])
                disputes.describe_cues(self.job, entries, 'sv')
                disputes.describe_cues(self.job, entries, 'sv')
                self.assertEqual(entries[0]['source_dispute_cues'], [2, 3, 4])
                self.assertEqual(entries[0]['reason'].count('2, 3, 4'), 1)

    def test_the_written_file_gives_the_screen_numbers(self):
        self.previous()
        texts = {1: 'Vi går hem nu.', 3: 'Du vet att vi inte kan stanna här längre än', 4: 'till i morgon, så vi går nu och tar med oss allt.', 5: 'Kom nu då.'}
        rows = [dict(id=1, start=5., end=8., source='We go home now.'), *self.parts(3.), dict(id=5, start=16., end=18., source='Come now.')]
        rows = [{**r, 'sv': texts[r['id']], 'source_language': 'en'} for r in rows]
        self.find(rows)
        written = {}
        def publish(database, job, media, target, candidate, count, cancelled):
            path = self.root / 'out.srt'
            path.write_bytes(candidate.encode())
            written['cues'] = candidate.strip().split('\n\n')
            return path
        with patch.object(worker.publication, 'publish', side_effect=publish), patch.object(worker, 'update_job'), \
                patch.object(worker, 'subtitle_candidates', return_value=[self.root / 'out.srt']), \
                patch('target_outcome.prepare', return_value=dict(grade='uncertain')), patch.object(worker, '_describe_written'), \
                patch.object(worker, 'note_report_error'):
            doubtful = self.report(rows)
            worker.write_srt(self.job, Path(self.media), rows)
        disputes.describe_cues(self.job, doubtful, 'sv')
        entry, = doubtful
        numbers = [n for n, cue in enumerate(written['cues'], 1) if not any(t in cue for t in ('hem nu', 'Kom nu'))]
        self.assertGreaterEqual(len(numbers), 2)
        self.assertEqual(entry['source_dispute_cues'], numbers)

    def test_display_parts_with_one_id_are_one_entry(self):
        self.previous()
        self.find([self.row])
        parts = [{**self.row, 'end': 10.9, 'source': 'one two'}, {**self.row, 'start': 11., 'source': 'three four'}]
        self.assertEqual(len(self.report(parts)), 1)

    def test_joined_row_finds_a_dispute_on_a_former_part(self):
        parts = self.parts()
        parts[1]['source_unclear'] = True
        self.previous(parts)
        self.assertEqual(self.find([self.row]), {3: 10})

    def test_speaker_stream_and_text_are_part_of_the_identity(self):
        self.previous()
        self.assertEqual(self.find([{**self.row, 'speaker': 1}]), {})
        self.assertEqual(self.find([{**self.row, 'source': 'one two three five'}]), {})
        self.assertEqual(self.find([{**self.row, 'source': 'One two, three four.'}]), {3: 10})
        self.assertEqual(self.find([{**self.row, 'speaker': 1, 'id': 9}, self.row]), {3: 10})
        self.job['audio_stream'] = 2
        self.assertEqual(self.find([self.row]), {})

    def test_translation_cannot_lose_an_open_dispute(self):
        self.previous()
        self.find([self.row])
        self.assertEqual(self.find([{**self.row, 'end': 13., 'source': 'one two three for'}], keep=True), {3: 10})

    def test_a_padded_row_confirmed_now_closes_the_dispute(self):
        self.previous()
        self.find([self.row])
        padded = {**self.row, 'end': 13., 'reading_time_source_end': 12.}
        record = self.record(padded, TEXT)
        record['vote'].update(status='confirmed', confirmed=True, source_hash=digest(TEXT),
                              verified_support=dict(mode='verified', would_apply=True))
        self.job['reread_rows'] = [record]
        self.assertEqual(self.find([padded], keep=True), {})

    def test_snapshot_keeps_the_identity(self):
        row = {**self.row, 'end': 13., 'reading_time_source_end': 12., 'track': 1}
        with patch.object(worker, 'SOURCE_TRANSCRIPTS', self.root):
            target = worker.save_source_transcript({**self.job}, self.media, [row], 'x', 'y')
        saved = json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual((saved['audio_stream'], saved['rows'][0]['speaker'], saved['rows'][0]['track']), (1, 0, 1))


if __name__ == '__main__':
    unittest.main()
