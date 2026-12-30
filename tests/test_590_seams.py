import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import standard_edges
import speech_inventory
import seam_reread as reread
import unread_speech
import worker
from language_readers import READERS, timed_rows
from region_routing import _same_word, join_seams

B = 84.
DEVICES = ('cpu', 'cuda', 'cloud-vast', 'cloud-runpod')


def word(text, a, b, **extra):
    return dict(text=text, start=a, end=b, **extra)


def record(start, end, lower, upper, items, language='sv', **extra):
    region = dict(start=start, end=end, owner_start=lower, owner_end=upper, language=language,
                  reader=dict(READERS[language]), **extra)
    reading = dict(text=' '.join(w['text'] for w in items),
                   items=[{**w, 'start': w['start']-start, 'end': w['end']-start} for w in items])
    return dict(**region, status='timed', timed_reading=reading, rows=timed_rows(reading, region))


def seam(left, right, *, lx=None, rx=None, **extra):
    records = [record(0., B+2, 0., B, left, **{**extra, **(lx or {})}), record(B-2, 100., B, 100., right, **{**extra, **(rx or {})})]
    rows = [r for item in records for r in item['rows']]
    return records, rows, join_seams(records, rows)


def texts(rows):
    return [w['text'] for r in sorted(rows, key=lambda r: r['start']) for w in r['asr_words']]


class Designations(unittest.TestCase):
    def same(self, a, b, language='en'):
        return _same_word(word(a, 1., 1.3, language=language), word(b, 1., 1.3, language=language))

    def test_different_designations_are_different_words(self):
        for a, b in (('AA12', 'BA12'), ('A12B', 'AB12'), ('12A', '12B'), ('007', '7'), ('SN-0012', 'SN-12'), ('V2', '2'),
                     ('A4', '4'), ('A4', 'B4'), ('10-12', '1012'), ('1/2', '12'), ('X1.2', 'X12'), ('C++', 'C'), ('C#', 'C'),
                     ('A+', 'A'), ('12A', '12th'), ('AB12', 'BA12'), ('A-1-2', 'A12'), ('5g', '5kg'), ('5mW', '5MW'),
                     ('90%', '90'), ('-5', '5'), ('B-52', '52')):
            with self.subTest(a=a, b=b):
                self.assertFalse(self.same(a, b))
                self.assertFalse(self.same(b, a))

    def test_allowed_spellings_of_one_value_stay_one_word(self):
        for a, b in (('AA12', 'aa12'), ('B-52', 'B52'), ('AA12', 'AA12.'), ('15km', '15 km'), ('fifteen', '15'), ('07:30', '7:30'),
                     ('1,50', '1.50'), ('$5', '5$'), ('5kg', '5 kg'), ('5KG', '5kg'), ('№12', '#12'), ('#12', '12'), ('0.5', '0,5')):
            with self.subTest(a=a, b=b):
                self.assertTrue(self.same(a, b))
                self.assertTrue(self.same(b, a))

    def test_two_serial_numbers_in_one_place_are_a_visible_conflict(self):
        for left, right in ((-.03, -.01), (.01, .03), (-.02, .02), (.02, -.02)):
            with self.subTest(left=left, right=right):
                _, rows, events = seam([word('Bil', B-1, B-.7), word('AA12', B-.2+left, B+.2+left)],
                                       [word('Bil', B-1, B-.7), word('BA12', B-.2+right, B+.2+right), word('kör.', B+.5, B+.8)])
                self.assertEqual(len([t for t in texts(rows) if t in ('AA12', 'BA12')]), 1)
                conflict = [e for e in events if e['status'] == 'seam_conflict']
                self.assertEqual({conflict[0]['text'], *conflict[0]['rival']}, {'AA12', 'BA12'})


class Speakers(unittest.TestCase):
    def pair(self, lx=None, rx=None, shift=.1, left_context=(), right_context=(), li=None, ri=None):
        return seam([*left_context, word('Ja', B-.15-shift/2, B+.15-shift/2, **(li or {}))],
                    [*right_context, word('Ja', B-.15+shift/2, B+.15+shift/2, **(ri or {}))], lx=lx, rx=rx)

    def test_known_speakers_from_the_record_reach_the_seam(self):
        for a, b in ((0, 1), ('A', 'B'), (1, 0)):
            with self.subTest(a=a, b=b):
                _, rows, events = self.pair(dict(speaker=a), dict(speaker=b))
                self.assertEqual(texts(rows), ['Ja', 'Ja'])
                self.assertNotIn('duplicate_removed', [e['status'] for e in events])
        _, rows, events = self.pair(dict(speaker_id=0), dict(speaker_id=0))
        self.assertEqual(texts(rows), ['Ja'])
        self.assertEqual(rows[0]['speaker'], 0)

    def test_tracks_and_channels_never_merge(self):
        for key in ('track', 'channel'):
            with self.subTest(key=key):
                _, rows, _ = self.pair({key: 1}, {key: 2})
                self.assertEqual(texts(rows), ['Ja', 'Ja'])

    def test_unknown_speaker_needs_support_of_its_own(self):
        _, rows, events = self.pair(dict(speaker=0), {}, shift=.1)
        self.assertEqual(texts(rows), ['Ja'])
        event = next(e for e in events if e['status'] == 'duplicate_removed')
        self.assertEqual(event['speaker_basis'], 'overlapping_measurement')

        _, rows, events = self.pair(dict(speaker=0), {}, shift=.24)
        self.assertEqual(texts(rows), ['Ja', 'Ja'])
        self.assertIn('seam_speaker_unproved', [e['status'] for e in events])

    def test_speaker_zero_only_compares_in_its_own_scope(self):
        for key in ('segmentation', 'speaker_reader'):
            with self.subTest(key=key):
                _, rows, _ = self.pair({'speaker': 0, key: 'one'}, {'speaker': 1, key: 'two'}, shift=.1)
                self.assertEqual(texts(rows), ['Ja'])
                _, rows, _ = self.pair({'speaker': 0, key: 'one'}, {'speaker': 0, key: 'two'}, shift=.24)
                self.assertEqual(texts(rows), ['Ja', 'Ja'])

    def test_two_voices_both_dropped_are_both_kept(self):
        _, rows, events = seam([word('Först.', 1., 2.), word('Ja', B+.02, B+.2)],
                               [word('Ja', B-.25, B-.05), word('Sen.', B+2, B+2.4)], lx=dict(speaker=0), rx=dict(speaker=1))
        self.assertEqual(texts(rows), ['Först.', 'Ja', 'Ja', 'Sen.'])
        self.assertEqual({r['speaker'] for r in rows}, {0, 1})
        self.assertEqual([e['status'] for e in events].count('lost_word_kept'), 2)

    def test_word_labels_follow_an_inserted_word(self):
        _, rows, _ = seam([word('Först.', 1., 2., speaker=0), word('Ja', B-.05, B+.17, speaker=0, channel=1)],
                          [word('Ja', B-.15, B+.05, speaker=0, channel=1), word('Sen.', B+2, B+2.4, speaker=0)],
                          lx=dict(speaker=0), rx=dict(speaker=0))
        self.assertEqual(texts(rows), ['Först.', 'Ja', 'Sen.'])
        kept = next(w for r in rows for w in r['asr_words'] if w['text'] == 'Ja')
        self.assertEqual((kept['speaker'], kept['channel']), (0, 1))


LEFT = [word('Det', B-1, B-.7), word('nu', B-.1, B+.2)]
RIGHT = [word('Det', B-1, B-.7), word('inte', B-.2, B+.1), word('Sedan.', B+1.5, B+1.9)]


class Reread(unittest.TestCase):
    def run_inventory(self, heard, *, device='cpu', witness=None, left=LEFT, right=RIGHT, enabled=True, used=0, error=None, lx=None, rx=None):
        records = [record(0., B+2, 0., B, left, **(lx or {})), record(B-2, 100., B, 100., right, **(rx or {}))]
        regions = [{k: v for k, v in r.items() if k not in ('status', 'rows', 'timed_reading')} for r in records]
        job, calls = {'id': -1, '_edge_windows_used': used}, []

        def read(job, media, models, device, region, clip, **kwargs):
            clip.write_bytes(b'synthetic')
            for r in records:
                if (region['start'], region['end']) == (r['start'], r['end']):
                    return copy.deepcopy(r['timed_reading'])
            calls.append(region)
            if error:
                raise error
            return dict(text=' '.join(w['text'] for w in heard),
                        items=[{**w, 'start': w['start']-region['start'], 'end': w['end']-region['start']} for w in heard])

        def confirm_words(worker, job, device, clip, region, candidates):
            plan = job['language_reader_plan']
            spans = [(w['start'], w['end']) for r in candidates for w in r['asr_words']]
            self.assertFalse(standard_edges._touches_blocked(spans, standard_edges.blocked_spans(plan)))
            self.assertTrue(all(region['owner_start'] <= a < b <= region['owner_end'] for a, b in spans))
            return witness

        nothing = Mock(return_value=None)
        with TemporaryDirectory() as folder, patch.object(speech_inventory, 'route', return_value=(regions, Path('pcm'))), \
                patch.object(worker, 'read_language_region', side_effect=read), patch.object(worker, 'update_job'), \
                patch.object(worker, 'save_asr_trace'), patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'release_cloud_gpu_memory'), patch.object(worker, 'UNREAD_SPEECH_ENABLED', False), \
                patch.object(reread, 'allowed', return_value=enabled), patch.object(reread, 'blocked_reader', return_value=None), \
                patch.object(unread_speech, 'confirm_gap', side_effect=confirm_words) as confirm, \
                patch('reader_timing.align_result', side_effect=lambda w, j, m, d, r, c, reading, **options: reading), \
                patch('timing_comparison.compare', nothing), patch('gap_words.check_gap_words', nothing):
            rows = speech_inventory.read_inventory(worker, job, Path('media'), Mock(), device,
                                                 dict(duration_seconds=100., audio_sha256='a'*64), folder)
        return job, rows, calls, confirm

    def conflicts(self, job):
        return [e for e in job['language_reader_plan']['seam_joins'] if e['status'] == 'seam_conflict']

    def test_a_confirmed_reading_over_both_sides_settles_the_word_on_every_device(self):
        for device in DEVICES:
            for heard, expected in ((RIGHT, 'inte'), (LEFT, 'nu')):
                with self.subTest(device=device, expected=expected):
                    job, rows, calls, confirm = self.run_inventory(heard, device=device)
                    self.assertEqual(texts(rows), ['Det', expected, 'Sedan.'])
                    self.assertEqual(len(calls), 1)
                    self.assertLess(calls[0]['start'], B-1)
                    self.assertGreater(calls[0]['end'], B+1)
                    self.assertEqual(job['_edge_windows_used'], 1)
                    self.assertEqual(self.conflicts(job), [])
                    self.assertEqual(reread.open_conflicts(job, rows), [])
                    self.assertEqual(confirm.call_count, 1)

    def test_every_unsettled_case_stays_visible_with_both_words(self):
        third = [word('Det', B-1, B-.7), word('visst', B-.15, B+.15)]
        for name, options in dict(third=dict(heard=third), empty=dict(heard=[word('Det', B-1, B-.7)]),
                                  witness=dict(heard=RIGHT, witness='disagreement'), budget=dict(heard=RIGHT, used=99),
                                  off=dict(heard=RIGHT, enabled=False), failed=dict(heard=RIGHT, error=OSError('x')),
                                  rejected=dict(heard=RIGHT, error=ValueError('x'))).items():
            with self.subTest(name=name):
                job, rows, calls, _ = self.run_inventory(**options)
                self.assertEqual(texts(rows), ['Det', 'Sedan.'])
                self.assertEqual(len(self.conflicts(job)), 2)
                self.assertTrue(all(e['reread_status'] for e in self.conflicts(job)))
                entry, = reread.open_conflicts(job, rows)
                self.assertIn('nu', entry['reason'])
                self.assertIn('inte', entry['reason'])
                self.assertTrue(set(entry['ids']) <= {r['id'] for r in rows})
                with patch.object(worker, 'STANDARD_PIPELINE', True):
                    found = worker.collect_doubtful_rows(job, [{**r, 'sv': 'x'} for r in rows])
                self.assertEqual(sum('nu' in e['reason'] and 'inte' in e['reason'] for e in found), 1)
                self.assertLessEqual(len(calls), 1)

    def test_an_open_seam_blocks_later_reads_and_a_later_confirmation_closes_the_report(self):
        job, rows, _, _ = self.run_inventory([], witness='x', left=[word('Det', B-1, B-.7), word('nu', B-.25, B+.05)])
        self.assertTrue(standard_edges.blocked_spans(job['language_reader_plan']))
        row = next(r for r in rows if 'nu' in r['source'])
        entries = reread.add_entries(job, [{**r, 'end': r['end']+.2} if r is row else r for r in rows], [], {row['id']})
        self.assertEqual(entries, [])
        self.assertEqual(len(reread.add_entries(job, rows, [])), 1)

    def test_two_languages_are_never_settled_by_one_reader(self):
        job, rows, calls, _ = self.run_inventory(RIGHT, rx=dict(language='de'))
        self.assertEqual(calls, [])
        self.assertEqual({e['reread_status'] for e in self.conflicts(job)}, {'language_differs'})

    def test_cancellation_is_never_swallowed(self):
        with self.assertRaises(worker.JobCancelled):
            self.run_inventory(RIGHT, error=worker.JobCancelled('stop'))

    def test_a_word_the_owner_replaced_with_another_is_a_conflict_too(self):
        left = [word('Det', B-1, B-.7), word('nu', B-.25, B+.05)]
        _, rows, events = seam(left, RIGHT)
        self.assertEqual(texts(rows), ['Det', 'nu', 'Sedan.'])
        event = next(e for e in events if e['text'] == 'inte')
        self.assertEqual((event['status'], event['rival'], event['kept']), ('seam_conflict', ['nu'], True))
        job, rows, _, _ = self.run_inventory(RIGHT, left=left)
        self.assertEqual(texts(rows), ['Det', 'inte', 'Sedan.'])
        self.assertEqual(self.conflicts(job), [])

    def test_a_failed_change_restores_every_row(self):
        records, rows, events = seam([word('Det', B-1, B-.7), word('nu', B-.25, B+.05)], RIGHT)
        before = copy.deepcopy(rows)
        with patch('region_routing._insert', return_value='ordet överlappar en annan replik'):
            self.assertIsNotNone(reread.apply(records, rows, [e for e in events if e.get('reread')], 'right'))
        self.assertEqual(rows, before)
        self.assertEqual([r for x in records for r in x['rows']], before)


if __name__ == '__main__':
    unittest.main()


class IsolatedTimes(unittest.TestCase):
    def test_isolated_words_cannot_return_as_seam_evidence(self):
        from region_routing import _seam_words
        reading = dict(isolate_untimed=True, items=[dict(text='a', start=.2, end=.5),
                                                   dict(text='b', start=.5, end=.5)])
        for field in ('timed_reading', 'reading'):
            record = {'start': 2., field: reading}
            self.assertEqual([w['text'] for w in _seam_words(record)], ['a'])
