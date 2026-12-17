import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import extra_library
import server


def media(name, **kwargs):
    return dict(name=name, path='/extra/' + name, size_bytes=12345, kind='media', probe={}, **kwargs)


class ExtraTests(unittest.TestCase):
    def setUp(self):
        self.items = [media('A.mkv'), media('B.mp4', embedded_sv_exists=True),
                      media('C.mp4', ai_sv_exists=True, ai_sv_path='/extra/C.ai.sv.srt'), media('D.mp4')]
        self.jobs = {'/extra/D.mp4': dict(id=45, status='transcribing', progress=37, message='Test')}

    def page(self, show='all', ignore=False, lang='sv'):
        with patch.object(server.opensubtitles, 'enabled', return_value=False):
            return server.render_extra_page({'items': self.items}, {}, self.items, self.jobs,
                                            ignore, show, 'secret', False, '', lang)

    def test_overview_excludes_running_from_other_groups(self):
        page = self.page()
        self.assertEqual(page.count('data-name='), 4)
        self.assertEqual(page.count("aria-current='page'"), 1)
        for group, count in [('all', 4), ('missing', 1), ('available', 2), ('working', 1)]:
            self.assertRegex(page, f"extra-stat {group}[^<]*<svg.*?</svg><span>[^<]+</span><strong>{count}</strong>")
            self.assertEqual(self.page(group).count('data-name='), count)
        self.assertEqual(self.page('missing', ignore=True).count('data-name='), 2)
        self.assertNotIn('D.mp4', self.page('missing'))
        self.assertIn("name='return_show' value='working'", self.page('working'))
        self.assertIn("action='/jobs/cancel'", page)
        self.assertIn("<progress max='100' value='37'", page)
        self.assertNotIn("class='bulk-check'", self.page('working'))

    def test_track_badges_and_escaped_filenames(self):
        item = media("A & 'B'.mkv", mtime_ns=987000000)
        item['probe'] = dict(status='ok', video=[dict(index=0, codec='hevc', width=3840, height=2160,
                                                       hdr='HDR10+')], subtitle=[],
                             audio=[dict(index=i, codec='aac', language=code) for i, code in
                                    enumerate(('swe', 'sv-SE', 'eng', 'und'), start=1)])
        self.items = [item]
        page = self.page()
        for fragment in ('>4K<', '>HDR10+<', '>MKV<', '>SV / EN<', "data-added='987' data-legacy",
                         "A &amp; &#x27;B&#x27;</strong>", '3840×2160', 'data-extra-date-note'):
            self.assertIn(fragment, page)
        self.assertNotIn("A & 'B'", page)
        self.assertIn('Create subtitle', self.page(lang='en'))

    def test_direct_and_secondary_actions(self):
        page = self.page('available')
        self.assertIn("class='extra-primary'><a class='small-link' href='/subtitles/view?", page)
        self.assertIn('Visa undertext', page)
        self.assertIn("class='extra-options'", page)
        self.assertIn("action='/jobs/delete'", page)
        self.assertIn("name='recreate'", page)
        self.assertNotIn("action='/jobs/delete'", self.page('missing'))

    def test_filter_redirects_are_scoped_to_the_originating_library(self):
        for kind in ('movie', 'episode', 'media'):
            for show in ('working', 'available', 'missing'):
                self.assertEqual(server.library_return_path(kind, 'queued', show),
                                 f'/library?kind={kind}&job=queued&show={show}')
            self.assertEqual(server.library_show('invalid', kind), 'all')

    def test_all_libraries_preserve_known_dates_without_inventing_old_dates(self):
        previous = [media('A.mkv'), media('B.mp4', extra_added_ms=123)]
        self.items[3]['kind'] = 'movie'
        extra_library.remember_additions(self.items, previous, 456)
        self.assertEqual([x.get('extra_added_ms') for x in self.items], [None, 123, 456, 456])
        rescanned = [media('C.mp4')]
        extra_library.remember_additions(rescanned, self.items, 789)
        self.assertEqual(rescanned[0]['extra_added_ms'], 456)

    def test_release_suffix_cleaning_is_conservative(self):
        for name, title in [('Example.Movie.2026.2160p.WEB-DL.H265.HDR.mkv', 'Example Movie (2026)'),
                            ('A.B.C.mp4', 'A.B.C'), ('A.4K.mp4', 'A.4K'), ('1917.1080p.mp4', '1917.1080p'),
                            ('The.720p.Club.mp4', 'The.720p.Club'), ('Space 1999 - Part 2.mp4', 'Space 1999 - Part 2')]:
            self.assertEqual(extra_library.display_title(name), title)

    def test_collisions_keep_searchable_original_names_and_paths(self):
        self.items = [media('Sample.1080p.mp4'), media('Sample.2160p.mkv')]
        page = self.page()
        for item in self.items:
            self.assertIn(f">{item['name']}</strong>", page)
            self.assertIn(f"value='{item['path']}'", page)
        self.assertNotIn('>Sample</strong>', page)

    def test_coverage_counts_actual_text_during_recreation(self):
        self.jobs['/extra/C.mp4'] = dict(id=79, status='restarting')
        page = self.page(ignore=True)
        self.assertIn('<b data-share>50%</b>', page)
        self.assertIn("data-source='ai'", page)
        self.assertIn("data-source='embedded'", page)
        self.assertIn("class='scan-menu'", page)
        self.assertIn("class='extra-compact'", page)
        self.assertEqual(page.count('data-facet='), 4)

    def test_real_failures_do_not_include_cancelled_jobs(self):
        self.jobs = {item['path']: dict(id=i+1, status=state) for i, (item, state) in
                     enumerate(zip(self.items, ('failed', 'quality_failed', 'cancelled', 'deleted')))}
        page = self.page()
        self.assertEqual(page.count(' data-failed'), 2)
        self.assertNotIn('data-stage=', page)

    def test_progress_model_is_escaped_and_stage_is_reset_on_new_job(self):
        job = self.jobs['/extra/D.mp4']
        job.update(model='<model>', message='ASR · fönster 2 av 15', updated_at='2026-12-17T14:00:00Z')
        page = self.page('working')
        self.assertIn("data-done='2' data-total='15'", page)
        self.assertIn("class='live-model'>&lt;model&gt;", page)
        stage = page.split("data-stage='")[1].split("'")[0]
        job['id'] += 1
        self.assertNotIn(stage, self.page('working'))
        job['status'] = 'queued'
        self.assertNotIn("class='live-model'", self.page('working'))
        self.assertNotIn('data-stage=', self.page('working'))

    def test_audio_and_technical_details_accept_missing_metadata(self):
        item = self.items[0]
        item['probe'] = dict(status='ok', video=[dict(index=0, width=1920, height=800, hdr='Dolby Vision')],
                             audio=[dict(index=1, language='und', codec='eac3', channels=6, title='<bad>')],
                             subtitle=[dict(index=2, language='fra', codec='hdmv_pgs_subtitle', forced=True)])
        page = self.page()
        for fragment in ("data-quality='1080p'", '1920×800', 'Dolby Vision', 'DD+', '6 ch',
                         'data-unknown', 'bildbaserad', 'tvingad', '&lt;bad&gt;'):
            self.assertIn(fragment, page)
        self.assertNotIn('<bad>', page)
