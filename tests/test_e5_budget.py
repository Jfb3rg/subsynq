from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import cue_tails as tails
import music_check as music
import short_gaps as gaps
import reader_timing as timing
import unread_speech as unread
from language_regions import generalist_fallback
from speech_intervals import distribute
from test_music_dialogue_check import undecided
import worker


def clips(n, **extra):
    return [dict(start=i * 3.0, end=i * 3.0 + 1.0, language='fr', status='candidate', **extra) for i in range(n)]


class Budgets(unittest.TestCase):
    def test_move_a_high_risk_through_the_track_and_return_unused_slots(self):
        for pos in (0, 15, 29):
            items = clips(30)
            items[pos]['risk'] = 1
            stats = {}
            chosen = distribute(items, 6, stats, risk=lambda i: i.get('risk', 0))
            self.assertIn(items[pos], chosen)
            self.assertEqual({int(c['start'] // 30) for c in chosen}, {0, 1, 2})
            self.assertEqual(len(stats['skipped']), 24)
            self.assertTrue(all(g['reason'] == 'budget' for g in stats['skipped']))
        items[0]['end'] = 83
        self.assertEqual(len(distribute(items, 19, {})), 19)

    def test_155_real_unread_regions_are_limited_to_150(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            plan = {'readings': []}
            w = Mock(SourceQualityError=ValueError)
            w.read_language_region.return_value = dict(text='', items=[])
            unread.read_unread_speech(
                w, {'id': 1}, None, Mock(), device, None, clips(155), [], plan, Path('/tmp'), 470
            )
            stats = plan['budgets']['unread']
            self.assertEqual(
                (stats['possible'], stats['selected'], stats['performed'], stats['recovered']), (155, 150, 150, 0)
            )
            self.assertEqual(len(stats['skipped']), 5)
            self.assertTrue(any(r['owner_start'] > 400 for r in plan['readings']))
            self.assertEqual(len(plan['readings']), w.read_language_region.call_count)

    def test_two_independent_short_gap_limits_do_not_enable_dormant_checks(self):
        w = Mock(JobCancelled=worker.JobCancelled, SourceQualityError=ValueError)
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            units = clips(9, strict_vad_speech=True)
            for u in units:
                u['native_observations'] = [
                    dict(start=u['start'], end=u['end'], language='en', language_probability=0.9)
                ]
            routing = dict(duration_seconds=29.0, units=units, strict_speech=units, speech=units)
            plan = {}
            args = (w, {'id': 1}, None, Mock(), device, None, routing, [], plan, '/tmp')
            with patch.object(gaps, 'read_window', side_effect=ValueError('bad timing')) as read:
                gaps.recover_short_gaps(*args)
                gaps.recover_unread_language(*args)
            self.assertEqual(read.call_count, 4)
            self.assertEqual(set(plan['budgets']), {'short', 'unread_language'})
            for stats in plan['budgets'].values():
                self.assertEqual(
                    (stats['possible'], stats['limit'], stats['performed'], len(stats['skipped'])), (9, 2, 2, 7)
                )

    def test_unsupported_tails_cannot_consume_the_six_places(self):
        w = Mock(QWEN_TO_WHISPER={'french': 'fr'}, JobCancelled=worker.JobCancelled, SourceQualityError=ValueError)
        w.read_language_region.side_effect = ValueError('rejected')
        plans = [
            (
                None,
                dict(r, id=i, asr_words=[]),
                None,
                None,
                dict(r, reader={'id': 'fixture'}, language='no' if i < 6 else 'fr'),
            )
            for i, r in enumerate(clips(24))
        ]
        job = dict(id=1, media_path='sample')
        with (
            patch.object(tails, 'witness_allowed', return_value=None),
            patch.object(tails, '_paused', return_value=None),
            patch.object(tails, 'plans', return_value=plans),
        ):
            tails.verify(w, job, [], 'cpu')
        stats = job['language_reader_plan']['budgets']['cue_tails']
        self.assertEqual((stats['possible'], stats['performed'], len(stats['skipped'])), (18, 6, 12))
        self.assertEqual({int(c.args[4]['start'] // 18) for c in w.read_language_region.call_args_list}, {1, 2, 3})

    def test_timing_windows_are_selected_across_the_track(self):
        job = dict(language_reader_plan={})
        pending = [dict(r, args=({}, None, {}, []), risk=1) for r in clips(12)]

        def measure(*args, note=True):
            self.assertFalse(note)
            job['language_reader_plan'].setdefault('alignments', []).append({})
            return []

        with patch.object(timing, 'check_short_times', side_effect=measure) as check:
            timing.measure_selected(Mock(), job, Mock(), 'cpu', pending)
        self.assertEqual(check.call_count, 2)
        stats = job['language_reader_plan']['budgets']['short_timing']
        self.assertEqual((stats['performed'], len(stats['skipped'])), (2, 10))

    def test_twelve_music_checks_over_three_parts(self):
        with tempfile.TemporaryDirectory() as d:
            audio = Path(d) / 'pcm.wav'
            with wave.open(str(audio), 'wb') as out:
                out.setparams((1, 2, 16000, 0, 'NONE', ''))
                out.writeframes(bytes(80 * 32000))
            units = [undecided(i * 4.0, i * 4.0 + 3) for i in range(18)]
            job = {'id': 1}
            w = Mock(JobCancelled=worker.JobCancelled)
            scores = [dict(music=0.95, dialogue_db=-60.0) for _ in range(24)]
            with patch('cloud_runtime.music_measurements', return_value=scores):
                _, info = music.check(w, job, audio, units, device='cloud-gpu', remote=Mock())
            stats = job['language_reader_plan']['budgets']['music']
            self.assertEqual((stats['possible'], stats['performed'], stats['recovered']), (18, 12, 12))
            self.assertEqual({int(c['start'] // 24) for c in info['checked']}, {0, 1, 2})

    def test_generalist_threshold_uses_unique_seconds_before_rounding(self):
        known = dict(start=0, end=1, language='fr', status='candidate')
        for total, limit in ((20.0, 15.0), (600.0, 48.0)):
            for offset in (-0.001, 0, 0.001):
                u = dict(start=1, end=1 + limit + offset, status='unresolved')
                _, result = generalist_fallback([known, u, dict(u)], total)
                self.assertEqual('refused' in result, offset > 0)

    def test_paused_reader_filtered_before_selection(self):
        candidates = [dict(start=0.0, end=1.0, language='fr'), dict(start=2.0, end=3.0, language='en')]
        excluded = []
        w = Mock(STANDARD_PIPELINE=True, CONFIG='/config')
        with patch('language_packs.reader_state', side_effect=['paused', 'ready']):
            eligible = gaps.available_readers(w, 'cpu', candidates, excluded)
        self.assertEqual(eligible, candidates[1:])
        self.assertEqual(excluded[0]['reason'], 'paused')
