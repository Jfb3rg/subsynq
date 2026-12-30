from pathlib import Path
import unittest
from unittest.mock import patch
import language_readers
import server
import track_choice
import worker


class Tracks(unittest.TestCase):
    def setUp(self):
        self.tracks = [dict(index=1, language='eng', default=True),
                       dict(index=2, language='fra', original=True),
                       dict(index=3, language='fra', original=True, commentary=True)]

    def test_p13_manual_and_unambiguous_metadata(self):
        choose = language_readers.choose_full_audio_track
        self.assertEqual(choose(self.tracks)['index'], 2)
        self.assertEqual(choose(self.tracks, manual=1)['index'], 1)
        item = {'probe': dict(status='ok', audio=self.tracks)}
        html = server.render_audio_track_choice(item)
        self.assertIn('original', html.lower())
        self.assertIn('förval', html.lower())
        self.assertIn('Spår 2', html)
        self.tracks.append(dict(index=4, original=True, language='fra'))
        self.assertEqual(choose(self.tracks)['index'], 1)
        self.tracks[1].pop('original')
        self.tracks[-1]['language']='und'
        self.assertEqual(choose(self.tracks)['index'], 1)

    def test_p13_no_silent_fallback(self):
        wanted = track_choice.identity(dict(index=5,language='deu'))
        with patch.object(worker,'STANDARD_PIPELINE',True), patch.object(track_choice,'requested',return_value=wanted):
            for selected in (None, 5, 1):
                for tracks in ([], self.tracks):
                    with self.subTest(selected=selected, tracks=len(tracks)), patch.object(
                            worker, 'probe_media', return_value=dict(audio=tracks)), self.assertRaises(worker.SourceQualityError):
                        worker.select_audio_track(dict(id=9,audio_track=selected), Path('test'), None, 1., '/tmp')

    def test_p13_old_scan_is_not_a_promise_of_the_default_track(self):
        import library
        tracks = [{k: v for k, v in t.items() if k != 'original'} for t in self.tracks]
        previous = dict(probe=dict(status='ok', audio=tracks), size_bytes=1, mtime_ns=2, video_id='v')
        self.assertIsNone(library._reusable_probe(previous, 1, 2))
        self.assertIn('Skanna om', server.render_audio_track_choice(previous))
        previous['probe']['audio_roles_version'] = 1
        self.assertEqual(library._reusable_probe(previous, 1, 2), previous['probe'])
        self.assertIn('Spår 1', server.render_audio_track_choice(previous))

    def test_p13_unreadable_choice_is_not_an_automatic_choice(self):
        import sqlite3
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'probe_media',
                return_value=dict(audio=self.tracks)), patch.object(track_choice.sqlite3, 'connect',
                side_effect=sqlite3.OperationalError('locked')), self.assertRaises(worker.SourceQualityError):
            worker.select_audio_track(dict(id=9), Path('test'), None, 1., '/tmp')
