import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from subtitle_cleanup import (IDENTITY_VERSION, apply_filters, duplicate_key, guess_language, mark_stale, parse_filters,
                              scan_srt, video_identity)


class TargetSuffixLanguage(unittest.TestCase):
    def test_language_comes_from_the_end_not_the_video_name(self):
        self.assertEqual(guess_language("Film.en.ai.sv.srt"), "sv")
        self.assertEqual(guess_language("Film.sv.ai.en.srt"), "en")
        self.assertEqual(guess_language("Film.en.sv.ai.srt"), "sv")
        self.assertEqual(guess_language("Film.sv.forced.srt"), "sv")
        self.assertEqual(guess_language("Film.mkv.preview.ai.sv.srt"), "sv")
        self.assertEqual(guess_language("Film.en.mkv.preview.ai.sv.srt"), "sv")
        self.assertEqual(guess_language("Film.swe.srt"), "sv")

    def test_no_language_at_the_end_is_unknown(self):
        self.assertEqual(guess_language("Film.en.2.srt"), "")
        self.assertEqual(guess_language("Film.srt"), "")
        self.assertEqual(guess_language("Film.ai.srt"), "")


class VideoIdentity(unittest.TestCase):
    def test_mkv_and_mp4_preview_results_are_not_duplicates(self):
        files = ["Film.mkv", "Film.mp4", "Film.mkv.preview.ai.sv.srt", "Film.mp4.preview.ai.sv.srt"]
        mkv = duplicate_key("Film.mkv.preview.ai.sv.srt", "/m", files)
        mp4 = duplicate_key("Film.mp4.preview.ai.sv.srt", "/m", files)
        self.assertTrue(mkv and mp4)
        self.assertNotEqual(mkv, mp4)
        self.assertEqual(video_identity("Film.mkv.preview.ai.sv.srt", files)[0], "Film.mkv")

    def test_shared_stem_with_two_videos_is_ambiguous(self):
        files = ["Film.mkv", "Film.mp4", "Film.sv.srt", "Film.ai.sv.srt"]
        self.assertIsNone(video_identity("Film.sv.srt", files))
        self.assertEqual(duplicate_key("Film.sv.srt", "/m", files), "")
        self.assertEqual(duplicate_key("Film.ai.sv.srt", "/m", files), "")

    def test_single_video_still_groups_like_before(self):
        files = ["Film.mkv", "Film.sv.srt", "Film.ai.sv.srt", "Film.sv.forced.srt"]
        self.assertEqual(duplicate_key("Film.sv.srt", "/m", files), duplicate_key("Film.ai.sv.srt", "/m", files))
        self.assertNotEqual(duplicate_key("Film.sv.srt", "/m", files), duplicate_key("Film.sv.forced.srt", "/m", files))

    def test_standard_result_is_not_a_duplicate_of_an_ordinary_subtitle(self):
        files = ["Film.mkv", "Film.sv.srt", "Film.mkv.preview.ai.sv.srt"]
        self.assertNotEqual(duplicate_key("Film.sv.srt", "/m", files),
                            duplicate_key("Film.mkv.preview.ai.sv.srt", "/m", files))

    def test_language_word_in_video_name_belongs_to_the_video(self):
        files = ["Film.en.mkv", "Film.en.ai.sv.srt", "Film.en.sv.srt"]
        self.assertEqual(video_identity("Film.en.ai.sv.srt", files), ("Film.en.mkv", ["ai", "sv"]))
        self.assertEqual(duplicate_key("Film.en.ai.sv.srt", "/m", files), duplicate_key("Film.en.sv.srt", "/m", files))

    def test_unknown_words_or_two_languages_are_ambiguous(self):
        files = ["Film.mkv"]
        self.assertEqual(duplicate_key("Film.director.sv.srt", "/m", files), "")
        self.assertEqual(duplicate_key("Film.en.sv.srt", "/m", files), "")
        self.assertEqual(duplicate_key("Filmen.sv.srt", "/m", files), "")


class ScanAndAction(unittest.TestCase):
    def test_scan_shows_no_false_duplicates_and_filtered_action_skips_them(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SUBSYNQ_OUTPUT_MODE": ""}):
            root = Path(folder)
            for name in ("Film.mkv", "Film.mp4"):
                (root / name).write_bytes(b"v")
            for name in ("Film.sv.srt", "Film.swe.srt", "Film.mkv.sv.srt", "Film.mp4.sv.srt"):
                (root / name).write_text("1\n00:00:01,000 --> 00:00:02,000\nHej\n", encoding="utf-8")
            items = {item["name"]: item for item in scan_srt([root])}
            self.assertTrue(all(item["identity"] == IDENTITY_VERSION for item in items.values()))
            self.assertEqual(items["Film.sv.srt"]["dup_key"], "")
            self.assertEqual(items["Film.swe.srt"]["dup_key"], "")
            self.assertEqual(items["Film.mkv.sv.srt"]["dups"], 0)
            self.assertEqual(items["Film.mp4.sv.srt"]["dups"], 0)
            self.assertEqual(apply_filters(list(items.values()), parse_filters({"dupes": ["1"]})), [])

    def test_old_cached_duplicate_counts_are_not_acted_on(self):
        old = {"rel": "Film.sv.srt", "name": "Film.sv.srt", "kind": "other", "orphan": False, "mtime": 0,
               "dups": 1, "dup_key": "/m|film|sv|"}
        new = dict(old, identity=IDENTITY_VERSION, rel="Film.ai.sv.srt")
        found = apply_filters([old, new], parse_filters({"dupes": ["1"]}))
        self.assertEqual([item["rel"] for item in found], ["Film.ai.sv.srt"])

    def test_stale_is_not_guessed_between_mkv_and_mp4(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SUBSYNQ_OUTPUT_MODE": ""}):
            root = Path(folder)
            for name in ("Film.mkv", "Film.mp4"):
                (root / name).write_bytes(b"video")
            job = lambda name: {"status": "completed", "media_path": str(root / name),
                                "media_size_bytes": 1, "media_mtime_ns": 1}
            item = {"name": "Film.ai.sv.srt", "path": str(root / "Film.ai.sv.srt"), "kind": "ai"}
            both = mark_stale([dict(item)], {str(root / "Film.mkv"): job("Film.mkv"), str(root / "Film.mp4"): job("Film.mp4")})
            self.assertFalse(both[0]["stale"])
            one = mark_stale([dict(item)], {str(root / "Film.mkv"): job("Film.mkv")})
            self.assertTrue(one[0]["stale"])


class RecheckBeforeWrite(unittest.TestCase):
    @mock.patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE="")
    def test_second_video_after_scan_prevents_both_mutations(self):
        from subtitle_cleanup import trash_files, rewrap_files
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "Example.mkv").touch()
            text = root / "Example.ai.sv.srt"
            text.write_text("unchanged")
            self.assertFalse(scan_srt([root])[0]["ambiguous"])
            (root / "Example.mp4").touch()
            self.assertFalse(apply_filters(scan_srt([root]), parse_filters({"kind": ["all"]})))
            for action in (trash_files, rewrap_files):
                result = action([text], [root], root / "trash")
                self.assertIn("tvetydigt", result[-1][0][1])
                self.assertEqual(text.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
