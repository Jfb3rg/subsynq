import json
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import server
from i18n import LANGUAGES, t
from jobs import initialize_jobs

MISSING = {"path": "/movies/saknas.mkv", "name": "saknas.mkv", "kind": "movie", "size_bytes": 1,
           "ai_sv_exists": False, "embedded_sv_exists": False, "probe": {}}
HAS_AI = {"path": "/movies/har-ai.mkv", "name": "har-ai.mkv", "kind": "movie", "size_bytes": 1,
          "ai_sv_exists": True, "ai_sv_path": "/movies/har-ai.ai.sv.srt", "embedded_sv_exists": False, "probe": {}}
EMBEDDED = {"path": "/movies/inbaddad.mkv", "name": "inbaddad.mkv", "kind": "movie", "size_bytes": 1,
            "ai_sv_exists": False, "embedded_sv_exists": True, "probe": {}}


def episode(series, season_number, number, **changes):
    return {"path": f"/tv/{series}/Season {season_number}/{series} S{season_number:02d}E{number:02d}.mkv",
            "name": f"{series} S{season_number:02d}E{number:02d}.mkv", "kind": "episode", "series": series,
            "season": f"Season {season_number}", "season_number": season_number, "episode_number": number,
            "episode_code": f"S{season_number:02d}E{number:02d}", "size_bytes": 1,
            "ai_sv_exists": False, "embedded_sv_exists": False, "probe": {}, **changes}


class FilterBarTests(unittest.TestCase):
    def test_two_links_with_counts_and_the_current_one_marked(self):
        everything = server.render_library_filter("movie", "all", 3, 2, "sv")
        self.assertIn("href='/library?kind=movie'", everything)
        self.assertIn("href='/library?kind=movie&amp;show=missing'", everything)
        self.assertIn("Alla (3)", everything)
        self.assertIn("Bara utan undertext (2)", everything)
        self.assertEqual(everything.count("aria-current='true'"), 1)
        self.assertRegex(everything, r"aria-current='true'>Alla")
        missing = server.render_library_filter("episode", "missing", 3, 2, "en")
        self.assertRegex(missing, r"aria-current='true'>Only without a subtitle")
        self.assertIn("href='/library?kind=episode'", missing)

    def test_every_text_exists_in_every_language(self):
        for key in ("filter_label", "filter_all", "filter_missing", "filter_count", "filter_none_missing"):
            for lang in LANGUAGES:
                self.assertTrue(t(key, lang), (key, lang))
        self.assertEqual(t("filter_count", "sv").format(shown=2, total=9), "2 av 9 filer")

    def test_anything_but_missing_means_every_file(self):
        self.assertEqual(server.library_show("missing"), "missing")
        for value in ("", "all", "MISSING", "1", None):
            self.assertEqual(server.library_show(value), "all")


class FilterCarriedThroughFormsTests(unittest.TestCase):
    def test_the_filter_is_carried_by_every_form_of_a_row_and_the_bars(self):
        has_ai_row = server.render_media_row(HAS_AI, token="safe", show="missing")
        self.assertEqual(has_ai_row.count("name='return_show' value='missing'"), 2, 'delete and recreate')
        self.assertIn("name='return_show' value='missing'", server.render_media_row(MISSING, token="safe", show="missing"))
        job = {"id": 3, "status": "transcribing", "progress": 5, "message": "", "hardware": None, "model": None}
        self.assertIn("name='return_show' value='missing'", server.render_media_row(MISSING, token="safe", job=job, show="missing"))
        self.assertIn("name='return_show' value='missing'", server.render_bulk_bar("movie", "tok", "sv", "missing"))
        self.assertIn("name='return_show' value='missing'",
                      server.render_scan_buttons("movie", {"items": []}, False, "tok", "sv", "missing"))

    def test_the_plain_list_has_no_extra_field(self):
        for html in (server.render_media_row(HAS_AI, token="safe"), server.render_media_row(MISSING, token="safe"),
                     server.render_bulk_bar("movie", "tok"), server.render_scan_buttons("movie", {"items": []}, False, "tok")):
            self.assertNotIn("return_show", html)

    def test_the_filter_reaches_the_rows_of_the_seasons(self):
        items = [episode("Show", 1, 1)]
        self.assertIn("name='return_show' value='missing'", server.render_library(items, "episode", "tok", {}, False, "sv", "missing"))
        self.assertNotIn("return_show", server.render_library(items, "episode", "tok", {}, False, "sv"))
        body = server.render_series_body(items, "Show", "tok", {}, False, "sv", "missing")
        self.assertIn("name='return_show' value='missing'", body)

    def test_the_return_path_keeps_the_filter(self):
        self.assertEqual(server.library_return_path("movie", "queued"), "/library?kind=movie&job=queued")
        self.assertEqual(server.library_return_path("movie", "queued", "missing"), "/library?kind=movie&job=queued&show=missing")
        self.assertEqual(server.library_return_path("nonsense", "bulk", "missing"), "/library?kind=episode&job=bulk&show=missing")


class FilterPageTests(unittest.TestCase):
    ITEMS = [MISSING, HAS_AI, EMBEDDED,
             episode("Klar", 1, 1, ai_sv_exists=True, ai_sv_path="/tv/Klar/x.ai.sv.srt"),
             episode("Delvis", 1, 1), episode("Delvis", 1, 2, ai_sv_exists=True, ai_sv_path="/tv/Delvis/y.ai.sv.srt"),
             episode("Delvis", 2, 1, embedded_sv_exists=True)]

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        config = Path(self.folder.name)
        for patcher in (mock.patch.object(server, "CONFIG", config), mock.patch.object(server, "DATABASE", config / "subsynq.db")):
            patcher.start()
            self.addCleanup(patcher.stop)
        server.initialize()
        with sqlite3.connect(server.DATABASE) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan', ?)", (json.dumps({"scanned_at": None, "items": self.ITEMS}),))
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def get(self, query):
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{self.httpd.server_port}{query}", timeout=15).read().decode("utf-8")
        except urllib.error.HTTPError as error:
            self.fail(f"{query}: HTTP {error.code} {error.read().decode()[:300]}")

    def test_season_index_and_manifest_only_load_requested_episode(self):
        with mock.patch.object(server, 'LAZY_SERIES_MIN_EPISODES', 0):
            page = self.get('/library?kind=episode')
        for field in ("data-index=", "data-series=", "data-season=", "öppna säsonger"):
            self.assertIn(field, page)
        self.assertNotIn("form='bulk-form'", page)
        url = '/api/extra/rows?kind=episode'
        initial = json.loads(self.get(url))
        self.assertIn('tree', initial)
        self.assertEqual(initial['counts'], dict(all=4, working=0, missing=1, available=3))
        stamp = '&stamp=' + initial['stamp']
        key = server.extra_library.media_key(self.ITEMS[4]['path'])
        watched = json.loads(self.get(url+stamp+'&watch='+key))
        self.assertNotIn('tree', watched)
        self.assertEqual(watched['versions'], {key:initial['versions'][key]})
        self.assertFalse(watched['rows'])
        row = json.loads(self.get(url+'&ids='+key))['rows'][key]
        self.assertIn("data-code='S01E01'", row)
        self.assertIn("form='bulk-form'", row)
        self.assertFalse(json.loads(self.get(url+'&show=available&ids='+key))['rows'])
        self.assertFalse(json.loads(self.get('/api/extra/rows?kind=movie&ids='+key))['rows'])

    def test_progress_only_updates_affected_revision(self):
        path = self.ITEMS[4]['path']
        jobs = {path:dict(id=77,status='transcribing',progress=23)}
        with mock.patch.object(server,'latest_jobs',return_value=jobs):
            initial = server.extra_rows({'kind':['episode']})
        self.assertEqual(initial['counts']['working'],1)
        updated = {path:dict(jobs[path],progress=64)}
        with mock.patch.object(server,'latest_jobs',return_value=updated), mock.patch.object(
                server.extra_library,'snapshot',side_effect=AssertionError('unexpected full rebuild')):
            data = server.extra_rows({'kind':['episode'],'stamp':[initial['stamp']]})
        self.assertNotIn('tree', data)
        self.assertEqual([k for k,v in data['versions'].items() if v != initial['versions'][k]],
                         [server.extra_library.media_key(path)])

    def test_extra_controls_are_scoped_and_keep_actions_and_filter(self):
        items = [dict(MISSING, kind='media', name='A <test>.mp4', path='/extra/a.mp4'),
                 dict(HAS_AI, kind='media', name='B.mp4', path='/extra/b.mp4', ai_sv_path='/extra/b.ai.sv.srt')]
        with sqlite3.connect(server.DATABASE) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'",
                       (json.dumps({"scanned_at": None, "items": self.ITEMS + items}),))
        page = self.get('/library?kind=media')
        self.assertIn("<div class='extra-library'>", page)
        self.assertIn("class='extra-name' title='A &lt;test&gt;.mp4'>A &lt;test&gt;</strong>", page)
        self.assertIn("class='extra-search'", page)
        self.assertIn("class='extra-bulk'", page)
        self.assertIn("action='/jobs/delete'", page)
        self.assertIn("action='/jobs/start'", page)
        self.assertEqual(page.count("form='bulk-form'"), 2)
        filtered = self.get('/library?kind=media&show=missing')
        self.assertNotIn("data-name='B.mp4'", filtered)
        self.assertIn("name='return_show' value='missing'", filtered)
        available = self.get('/library?kind=media&show=available')
        self.assertIn("data-name='B.mp4'", available)
        self.assertNotIn("data-name='A &lt;test&gt;.mp4'", available)
        self.assertIn("name='return_show' value='available'", available)
        for kind in ('movie', 'episode'):
            regular = self.get('/library?kind=' + kind)
            for css in ('extra-library', 'extra-file', 'extra-search', 'extra-bulk'):
                self.assertIn(f"class='{css}'", regular)
            self.assertIn(f"data-kind='{kind}'", regular)
            self.assertNotIn("A &lt;test&gt;.mp4", regular)
            self.assertIn(f"/library?kind={kind}&amp;show=working", regular)

    def test_extra_poll_returns_only_requested_rows_in_the_active_group(self):
        items = [dict(MISSING, kind='media', name='A.mp4', path='/extra/a.mp4'),
                 dict(HAS_AI, kind='media', name='B.mp4', path='/extra/b.mp4')]
        with sqlite3.connect(server.DATABASE) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'",
                       (json.dumps({"items": self.ITEMS + items}),))
        path = '/api/extra/rows?show=missing'
        manifest = json.loads(self.get(path))
        self.assertEqual(manifest['counts'], dict(all=2, missing=1, available=1, working=0))
        self.assertEqual(manifest['coverage'], 1)
        self.assertEqual(manifest['rows'], {})
        self.assertEqual(len(manifest['versions']), 1)
        key = next(iter(manifest['versions']))
        response = json.loads(self.get(path + '&ids=' + key))
        self.assertIn("data-name='A.mp4'", response['rows'][key])
        self.assertNotIn('/movies/', str(response))
        self.assertFalse(json.loads(self.get('/api/extra/rows?show=available&ids=' + key))['rows'])
        self.assertIn('/api/extra/rows', self.get('/library?kind=movie'))
        for kind in ('movie','episode'):
            cross = json.loads(self.get(path+'&kind='+kind+'&ids='+key))
            self.assertNotIn(key, cross['versions'])
            self.assertEqual(cross['rows'], {})
            self.assertNotEqual(cross['context'], manifest['context'])
        self.assertIn('/api/extra/rows', self.get('/library?kind=media'))

    def test_extra_manifest_etag_and_stale_tabs(self):
        path = f"http://127.0.0.1:{self.httpd.server_port}/api/extra/rows"
        with urllib.request.urlopen(path, timeout=5) as response:
            tag = response.headers['ETag']
            context = json.load(response)['context']
        request = urllib.request.Request(path, headers={'If-None-Match':tag})
        with self.assertRaises(urllib.error.HTTPError) as same:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(same.exception.code, 304)
        with mock.patch.object(server, 'SCAN_TOKEN', 'replacement'):
            with urllib.request.urlopen(request, timeout=5) as response:
                self.assertNotEqual(json.load(response)['context'], context)
                self.assertNotEqual(response.headers['ETag'], tag)

    def test_extra_file_apis_require_login_and_never_accept_paths(self):
        for kind in ('thumb', 'history', 'reviews'):
            url = f'http://127.0.0.1:{self.httpd.server_port}/api/extra/{kind}?ids=/movies/movie.mp4'
            with mock.patch.object(server, 'auth_settings', return_value=('password','secret')):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(url, timeout=5)
                self.assertEqual(error.exception.code, 401)
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url, timeout=5)
            self.assertEqual(error.exception.code, 404)

    def test_empty_extra_has_no_filter_or_batch_actions(self):
        empty = self.get('/library?kind=media')
        self.assertIn("class='extra-library'", empty)
        self.assertIn("class='scan-actions'", empty)
        self.assertNotIn("class='extra-search'", empty)
        self.assertNotIn("id='bulk-form'", empty)

    def test_the_movie_list_shows_everything_by_default_and_only_the_missing_with_the_filter(self):
        everything = self.get("/library?kind=movie")
        for name in ("saknas.mkv", "har-ai.mkv", "inbaddad.mkv"):
            self.assertIn(name, everything)
        self.assertRegex(everything, r"extra-stat all[^<]+<svg.*?</svg><span>Alla filer</span><strong>3</strong>")
        self.assertRegex(everything, r"extra-stat missing[^<]+<svg.*?</svg><span>Saknar undertext</span><strong>1</strong>")
        self.assertIn("3 filer", everything)
        only = self.get("/library?kind=movie&show=missing")
        self.assertIn("saknas.mkv", only)
        self.assertNotIn("har-ai.mkv", only)
        self.assertNotIn("inbaddad.mkv", only)
        self.assertIn("1 av 3 filer", only)
        self.assertIn("name='return_show' value='missing'", only)
        self.assertNotIn("name='return_show' value='missing'", everything)

    def test_the_series_list_drops_finished_series_and_finished_episodes(self):
        only = self.get("/library?kind=episode&show=missing")
        self.assertIn("<h3>Delvis</h3>", only)
        self.assertNotIn("<h3>Klar</h3>", only)
        self.assertIn("Delvis S01E01", only)
        self.assertNotIn("Delvis S01E02", only)
        self.assertNotIn("Delvis S02E01", only)
        self.assertIn("1 av 4 filer", only)

    def test_when_nothing_is_missing_the_page_says_so_and_keeps_the_filter_links(self):
        with mock.patch.object(server, "needs_swedish_subtitle", lambda item, ignore=False: False):
            page = self.get("/library?kind=movie&show=missing")
        self.assertIn("Alla filer här har redan en svensk undertext.", page)
        self.assertIn("0 av 3 filer", page)
        self.assertIn("href='/library?kind=movie'", page)
        self.assertNotIn("class='bulk-check'", page)

    def test_an_empty_library_has_no_filter_bar(self):
        self.assertIn("class='extra-search'", self.get("/library?kind=episode"))
        with sqlite3.connect(server.DATABASE) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({"scanned_at": None, "items": []}),))
        page = self.get("/library?kind=movie&show=missing")
        self.assertNotIn("class='extra-search'", page)
        self.assertNotIn("id='bulk-form'", page)

    def test_the_lazy_series_body_honours_the_filter(self):
        everything = self.get("/library/series?series=Delvis")
        self.assertIn("Delvis S01E02", everything)
        self.assertIn("Delvis S02E01", everything)
        only = self.get("/library/series?series=Delvis&show=missing")
        self.assertIn("Delvis S01E01", only)
        self.assertNotIn("Delvis S01E02", only)
        self.assertNotIn("Delvis S02E01", only)
        self.assertIn("name='return_show' value='missing'", only)


class FilterRedirectTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(server.publication, 'disk_view', return_value='shown'))
        self.folder = tempfile.TemporaryDirectory()
        database = Path(self.folder.name) / "subsynq.db"
        initialize_jobs(database)
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("INSERT INTO metadata VALUES ('library_scan', ?)", (json.dumps({"scanned_at": None, "items": [MISSING, HAS_AI]}),))
        patcher = mock.patch.object(server, "DATABASE", database)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, fields):
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        body = urllib.parse.urlencode({"token": server.SCAN_TOKEN, "view_version": "shown", **fields}, doseq=True).encode()
        try:
            urllib.request.build_opener(NoRedirect).open(
                urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_port}{path}", body), timeout=10)
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Location") or error.read().decode()
        raise AssertionError("expected a redirect or error")

    def test_start_returns_to_the_filtered_list(self):
        status, location = self.post("/jobs/start", {"media_path": MISSING["path"], "return_show": "missing"})
        self.assertEqual((status, location), (303, "/library?kind=movie&job=queued&show=missing"))

    def test_start_without_the_filter_returns_to_the_plain_list(self):
        status, location = self.post("/jobs/start", {"media_path": MISSING["path"]})
        self.assertEqual((status, location), (303, "/library?kind=movie&job=queued"))

    def test_bulk_delete_and_restart_return_to_the_filtered_list(self):
        status, location = self.post("/jobs/bulk", {"action": "start", "return_kind": "movie", "return_show": "missing",
                                                    "media_path": [MISSING["path"]]})
        self.assertEqual(status, 303)
        self.assertTrue(location.startswith("/library?kind=movie&job=bulk&show=missing&bulk_action=start"), location)
        for removed, event in ((7, "deleted"), (None, "gone")):
            with mock.patch.object(server, "delete_subtitle_now", return_value=removed):
                status, location = self.post("/jobs/delete", {"media_path": HAS_AI["path"], "return_show": "missing"})
            self.assertEqual((status, location), (303, f"/library?kind=movie&job={event}&show=missing"))

    def test_an_unknown_filter_value_is_ignored(self):
        _, location = self.post("/jobs/start", {"media_path": MISSING["path"], "return_show": "<script>"})
        self.assertEqual(location, "/library?kind=movie&job=queued")


if __name__ == "__main__":
    unittest.main()
