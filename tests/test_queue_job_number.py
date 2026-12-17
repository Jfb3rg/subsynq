import re
import sys
import unittest

sys.path[:0] = ['/app']
import server


class QueueJobNumberTests(unittest.TestCase):
    def row(self, job, lang='sv'):
        return server.render_queue_job_row(job, {}, '', cancellable=False, lang=lang)

    def test_every_row_shows_the_job_number_before_the_file_name(self):
        html = self.row({'id': 7058, 'status': 'quality_failed', 'media_path': '/tv/x.mkv', 'media_name': "Sample series - Example title - A's clip.mkv"})
        self.assertRegex(html, r"class='job-no'[^>]*>#7058<")
        self.assertLess(html.index('#7058'), html.index('Example title'))
        self.assertIn("title='Jobb 7058'", html)

    def test_the_number_is_shown_for_running_and_finished_jobs_alike_and_in_english(self):
        for status in ('queued', 'transcribing', 'completed', 'failed', 'cancelled'):
            with self.subTest(status=status):
                self.assertIn('#7<', self.row({'id': 7, 'status': status, 'progress': 10, 'media_path': '/m.mkv', 'media_name': 'm'}))
        self.assertIn("title='Job 7'", self.row({'id': 7, 'status': 'completed', 'media_path': '/m.mkv', 'media_name': 'm'}, 'en'))

    def test_a_row_without_a_number_shows_none(self):
        for job_id in (None, 0, ''):
            with self.subTest(job_id=job_id):
                self.assertNotIn('job-no', self.row({'id': job_id, 'status': 'completed', 'media_path': '/m.mkv', 'media_name': 'm'}))

    def test_the_number_is_escaped_text_and_the_name_is_unchanged(self):
        html = self.row({'id': '7058<script>', 'status': 'completed', 'media_path': '/m.mkv', 'media_name': 'a & b'})
        self.assertNotIn('<script>', html)
        self.assertIn('a &amp; b', html)

    def test_the_style_is_part_of_the_stylesheet(self):
        css = open('/app/index.html', encoding='utf-8').read()
        self.assertRegex(css, r'\.job-no\s*\{')


if __name__ == '__main__':
    unittest.main()
