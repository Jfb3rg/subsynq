"""Synthetic tests for the artwork adapters: no real servers, keys or media."""
import http.server
import json
import socket
import threading
import time
import unittest
from unittest.mock import patch

import artwork_sources as a

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 64
SECRET = "s3cr3t-KEY-value"


def later(seconds=5.0):
    return time.monotonic() + seconds


class FakeHTTP:
    """Replaces artwork_sources._http with a route table and a call log."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, origin, path, headers, deadline, limit, public_only, label):
        self.calls.append(dict(host=origin.host, path=path, headers=dict(headers),
                               public_only=public_only, limit=limit))
        result = self.routes.get((origin.host, path))
        if result is None:
            result = self.routes.get(path, (404, b""))
        if callable(result):
            result = result()
        status, body = result
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        if len(body) > limit:
            raise a._TooLarge(f"{label}: response too large")
        return status, body

    def paths(self):
        return [c["path"] for c in self.calls]


class ProviderCase(unittest.TestCase):
    def setUp(self):
        a.clear()
        self.addCleanup(a.clear)

    def fake(self, routes):
        fake = FakeHTTP(routes)
        p = patch.object(a, "_http", fake)
        p.start()
        self.addCleanup(p.stop)
        return fake


class ValidateUrlTest(unittest.TestCase):
    def test_normalises_lan_and_public(self):
        self.assertEqual(a.validate_url(" HTTP://192.168.1.5:8096/ "), "http://192.168.1.5:8096")
        self.assertEqual(a.validate_url("https://Emby.LAN:443/emby/"), "https://emby.lan/emby")
        self.assertEqual(a.validate_url("http://10.0.0.2:80"), "http://10.0.0.2")
        self.assertEqual(a.validate_url("http://[fd12::5]:8096"), "http://[fd12::5]:8096")
        self.assertEqual(a.validate_url("http://172.17.0.3:7878/radarr"), "http://172.17.0.3:7878/radarr")

    def test_rejects_dangerous_or_malformed(self):
        bad = ["ftp://host", "http://", "http://user:pw@host", "http://host/?a=1", "http://host/#x",
               "http://127.0.0.1", "http://127.1", "http://2130706433", "http://0x7f000001",
               "http://localhost:8096", "http://a.localhost", "http://169.254.169.254",
               "http://[::1]", "http://[fe80::1]", "http://[::ffff:127.0.0.1]", "http://0.0.0.0",
               "http://100.100.100.200", "http://metadata.google.internal", "http://224.0.0.1",
               "http://host:99999", "http://host/../x", "http://ho st", "http://host/a b",
               "http://host\r\nX: y", "javascript:alert(1)", "", None, "http://[fd00:ec2::254]"]
        for url in bad:
            with self.subTest(url=url), self.assertRaises(ValueError):
                a.validate_url(url)

    def test_ip_policy(self):
        ip = a.ipaddress.ip_address
        self.assertTrue(a._ip_allowed(ip("192.168.0.10"), False))
        self.assertFalse(a._ip_allowed(ip("192.168.0.10"), True))
        self.assertTrue(a._ip_allowed(ip("8.8.8.8"), True))
        for bad in ("127.0.0.1", "169.254.169.254", "::1", "::ffff:169.254.169.254", "fd00:ec2::254",
                    "168.63.129.16", "100.64.0.1", "0.0.0.0", "64:ff9b::7f00:1"):
            self.assertFalse(a._ip_allowed(ip(bad), False), bad)


class LocalServer:
    """Real loopback HTTP server; only reachable when the IP policy is patched."""

    def __init__(self, routes):
        outer = self
        self.routes, self.requests = routes, []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append((self.path, dict(self.headers)))
                route = outer.routes.get(self.path, (404, {}, b""))
                status, headers, body = route
                if callable(body):
                    body(self)
                    return
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.handle_error = lambda *args: None  # client aborts are expected
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class HttpClientTest(unittest.TestCase):
    def setUp(self):
        a.clear()
        self.server = LocalServer({})
        self.addCleanup(self.server.close)
        real = socket.getaddrinfo

        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "emby.lan":
                return real("127.0.0.1", port, *args, **kwargs)
            return real(host, port, *args, **kwargs)
        for p in (patch.object(a.socket, "getaddrinfo", fake_getaddrinfo),
                  patch.object(a, "_ip_allowed", lambda ip, public_only: not public_only)):
            p.start()
            self.addCleanup(p.stop)
        self.cfg = {"url": f"http://emby.lan:{self.server.port}", "key": SECRET,
                    "roots": {"/movies": "/data/movies"}}

    def route(self, path, status=200, body=b"", headers=None):
        self.server.routes[path] = (status, headers or {}, body)

    def test_identity_uses_header_not_url(self):
        self.route("/System/Info", body=json.dumps({"Id": "abc", "Version": "4.8"}).encode())
        self.assertTrue(a.test_connection("emby", self.cfg, later()))
        path, headers = self.server.requests[0]
        self.assertEqual(path, "/System/Info")
        self.assertNotIn(SECRET, path)
        self.assertEqual(headers.get("X-Emby-Token"), SECRET)
        self.assertEqual(headers.get("Host"), f"emby.lan:{self.server.port}")

    def test_wrong_identity_is_false(self):
        self.route("/System/Info", body=b'{"hello": 1}')
        self.assertFalse(a.test_connection("emby", self.cfg, later()))

    def test_status_mapping_and_masked_errors(self):
        self.route("/System/Info", status=401)
        with self.assertRaises(PermissionError) as ctx:
            a.test_connection("emby", self.cfg, later())
        self.assertNotIn(SECRET, str(ctx.exception))
        self.route("/System/Info", status=302, headers={"Location": "http://169.254.169.254/"})
        with self.assertRaises(OSError) as ctx:
            a.test_connection("emby", self.cfg, later())
        self.assertIn("redirect", str(ctx.exception))
        self.assertEqual(len(self.server.requests), 2)  # redirect not followed
        self.route("/System/Info", status=500)
        with self.assertRaises(OSError) as ctx:
            a.test_connection("emby", self.cfg, later())
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertNotIn("emby.lan", str(ctx.exception))
        self.route("/System/Info", body=b"not json")
        with self.assertRaises(OSError):
            a.test_connection("emby", self.cfg, later())

    def test_image_limits_and_magic(self):
        origin = a._origin(self.cfg["url"])
        ctx = a._ctx("emby", self.cfg)
        self.route("/img/ok", body=PNG)
        self.route("/img/html", body=b"<html>")
        self.route("/img/big", body=JPEG + b"\x00" * 200)
        self.assertEqual(a._image(ctx, origin, "/img/ok", ctx.headers, later()), PNG)
        self.assertEqual(a._image(ctx, origin, "/img/html", ctx.headers, later()), b"")
        with patch.object(a, "IMAGE_LIMIT", 100):
            self.assertEqual(a._image(ctx, origin, "/img/big", ctx.headers, later()), b"")
        self.assertEqual(a._image(ctx, origin, "/img/missing", ctx.headers, later()), b"")

    def test_chunked_oversize_without_length(self):
        def chunked(handler):
            handler.send_response(200)
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            for _ in range(10):
                handler.wfile.write(b"40\r\n" + b"\xff" * 64 + b"\r\n")
            handler.wfile.write(b"0\r\n\r\n")
        self.server.routes["/img/chunk"] = (200, {}, chunked)
        origin, ctx = a._origin(self.cfg["url"]), a._ctx("emby", self.cfg)
        with patch.object(a, "IMAGE_LIMIT", 200):
            self.assertEqual(a._image(ctx, origin, "/img/chunk", ctx.headers, later()), b"")

    def test_slow_server_hits_deadline(self):
        def slow(handler):
            time.sleep(1.0)
            handler.send_response(200)
            handler.end_headers()
        self.server.routes["/System/Info"] = (200, {}, slow)
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            a.test_connection("emby", self.cfg, later(0.3))
        self.assertLess(time.monotonic() - start, 0.9)

    def test_expired_deadline_makes_no_request(self):
        with self.assertRaises(TimeoutError):
            a.test_connection("emby", self.cfg, time.monotonic() - 1)
        self.assertEqual(self.server.requests, [])

    def test_connection_refused_is_masked_oserror(self):
        cfg = dict(self.cfg, url="http://emby.lan:1")
        with self.assertRaises(OSError) as ctx:
            a.test_connection("emby", cfg, later())
        self.assertNotIsInstance(ctx.exception, PermissionError)
        self.assertNotIn(SECRET, str(ctx.exception))


class AddressPinningTest(unittest.TestCase):
    def test_loopback_resolution_refused_before_connect(self):
        server = LocalServer({"/System/Info": (200, {}, b'{"Id":"x","Version":"1"}')})
        self.addCleanup(server.close)
        real = socket.getaddrinfo
        with patch.object(a.socket, "getaddrinfo",
                          lambda h, p, *x, **k: real("127.0.0.1", p, *x, **k)), \
                patch.object(a.socket, "create_connection") as connect:
            with self.assertRaises(ValueError):
                a.test_connection("emby", {"url": f"http://emby.lan:{server.port}", "key": "k"}, later())
            connect.assert_not_called()
        self.assertEqual(server.requests, [])

    def test_mixed_dns_answers_refused(self):
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.5", 80)),
                   (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
        with patch.object(a.socket, "getaddrinfo", return_value=answers):
            with self.assertRaises(ValueError):
                a._resolve("emby.lan", 80, False, "emby")

    def test_tmdb_requires_public_address(self):
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.5", 443))]
        with patch.object(a.socket, "getaddrinfo", return_value=answers):
            with self.assertRaises(ValueError):
                a._resolve("api.themoviedb.org", 443, True, "tmdb")
            self.assertEqual(a._resolve("emby.lan", 443, False, "emby"), "192.168.1.5")

    def test_connects_to_checked_ip(self):
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.5", 8096))]
        with patch.object(a.socket, "getaddrinfo", return_value=answers), \
                patch.object(a.socket, "create_connection", side_effect=ConnectionRefusedError) as cc:
            with self.assertRaises(OSError):
                a.test_connection("emby", {"url": "http://emby.lan:8096", "key": "k"}, later())
        self.assertEqual(cc.call_args[0][0], ("192.168.1.5", 8096))


EMBY = {"url": "http://192.168.1.5:8096", "key": SECRET,
        "roots": {"/movies": "/mnt/films", "/tv": "/mnt/shows", "/extra": "/mnt/extra"}}
FOLDERS = [{"Name": "Films", "ItemId": "f1", "Locations": ["/mnt/films"]},
           {"Name": "Shows", "ItemId": "f2", "Locations": ["/mnt/shows/"]},
           {"Name": "Other", "ItemId": "f9", "Locations": ["/mnt/other"]},
           {"Name": "Extra", "ItemId": "f3", "Locations": ["/mnt/extra"]}]


def emby_items(parent, types, items, start=0, limit=a.EMBY_PAGE, total=None):
    q = a.urlencode({"ParentId": parent, "Recursive": "true", "IncludeItemTypes": types,
                     "Fields": "Path", "StartIndex": start, "Limit": limit,
                     "EnableImages": "false", "EnableUserData": "false"})
    return f"/Items?{q}", (200, {"Items": items, "TotalRecordCount": total if total is not None else len(items)})


def emby_img(item):
    return f"/Items/{item}/Images/Primary?maxWidth=1000&quality=90"


def target(level, path, root, **kw):
    t = {"level": level, "path": path, "root": root, "season": None, "episode": None,
         "imdb": None, "tmdb": None}
    t.update(kw)
    return t


class EmbyTest(ProviderCase):
    def routes(self):
        r = {"/Library/VirtualFolders": (200, FOLDERS)}
        r.update([emby_items("f1", "Movie", [
            {"Id": "m1", "Path": "/mnt/films/A (2000)/A.mkv"},
            {"Id": "m2", "Path": "/mnt/films/B (2001)/B.mkv"},
            {"Id": "evil", "Path": "/mnt/other/A.mkv"},
            {"Id": "../x", "Path": "/mnt/films/C/C.mkv"}])])
        r.update([emby_items("f2", "Series", [{"Id": "s1", "Path": "/mnt/shows/Show"}])])
        r.update([emby_items("f3", "Movie,Video,Episode,MusicVideo",
                             [{"Id": "x1", "Path": "/mnt/extra/clip.mp4"}])])
        r["/Shows/s1/Seasons?Fields=Path&EnableImages=false&EnableUserData=false&Limit=2000"] = (
            200, {"Items": [{"Id": "se1", "IndexNumber": 1}, {"Id": "se2", "IndexNumber": 2}]})
        r["/Shows/s1/Episodes?Fields=Path&EnableImages=false&EnableUserData=false&Limit=2000&Season=2"] = (
            200, {"Items": [{"Id": "e5", "IndexNumber": 5, "Path": "/mnt/shows/Show/Season 02/S02E05.mkv"}]})
        for item in ("m1", "m2", "s1", "se2", "e5", "x1"):
            r[emby_img(item)] = (200, JPEG + item.encode())
        return r

    def test_movie_by_exact_path_and_index_reused(self):
        fake = self.fake(self.routes())
        self.assertEqual(a.fetch("emby", EMBY, target("movie", "/movies/A (2000)/A.mkv", "/movies"), later()), JPEG + b"m1")
        self.assertEqual(a.fetch("emby", EMBY, target("movie", "/movies/B (2001)/B.mkv", "/movies"), later()), JPEG + b"m2")
        index_calls = [p for p in fake.paths() if p.startswith(("/Items?", "/Library"))]
        self.assertEqual(len(index_calls), 2)  # folders + one page, shared by both cards
        self.assertTrue(all("ParentId=f1" in p for p in fake.paths() if p.startswith("/Items?")))
        self.assertTrue(all(c["headers"].get("X-Emby-Token") == SECRET for c in fake.calls))
        self.assertTrue(all(SECRET not in c["path"] for c in fake.calls))

    def test_no_title_or_near_match(self):
        self.fake(self.routes())
        for path in ("/movies/A (2000)/a.mkv", "/movies/A (2000)/A.mkv.part", "/movies/A (2000)"):
            self.assertEqual(a.fetch("emby", EMBY, target("movie", path, "/movies"), later()), b"")

    def test_items_outside_root_and_bad_ids_ignored(self):
        self.fake(self.routes())
        index = a._emby_index(a._ctx("emby", EMBY), a._map(EMBY, a._target(
            target("movie", "/movies/A (2000)/A.mkv", "/movies"))), "movie", later())
        self.assertEqual(set(index.values()), {"m1", "m2"})

    def test_series_season_episode(self):
        fake = self.fake(self.routes())
        self.assertEqual(a.fetch("emby", EMBY, target("series", "/tv/Show", "/tv"), later()), JPEG + b"s1")
        self.assertEqual(a.fetch("emby", EMBY, target("season", "/tv/Show", "/tv", season=2), later()), JPEG + b"se2")
        self.assertEqual(a.fetch("emby", EMBY, target("season", "/tv/Show", "/tv", season=7), later()), b"")
        self.assertEqual(a.fetch("emby", EMBY, target(
            "episode", "/tv/Show/Season 02/S02E05.mkv", "/tv", season=2, episode=5), later()), JPEG + b"e5")
        self.assertEqual(a.fetch("emby", EMBY, target(
            "episode", "/tv/Show/Season 02/S02E06.mkv", "/tv", season=2, episode=6), later()), b"")
        self.assertEqual(sum(p.startswith("/Items?") for p in fake.paths()), 1)

    def test_extra_by_path_ignores_ids(self):
        self.fake(self.routes())
        self.assertEqual(a.fetch("emby", EMBY, target("extra", "/extra/clip.mp4", "/extra", imdb=1, tmdb=2), later()), JPEG + b"x1")

    def test_unmapped_library_and_paging_cap(self):
        routes = self.routes()
        routes["/Library/VirtualFolders"] = (200, [{"ItemId": "f9", "Locations": ["/elsewhere"]}])
        fake = self.fake(routes)
        self.assertEqual(a.fetch("emby", EMBY, target("movie", "/movies/A (2000)/A.mkv", "/movies"), later()), b"")
        self.assertFalse(any(p.startswith("/Items?") for p in fake.paths()))

    def test_paging_is_bounded(self):
        a.clear()
        def endless():
            return 200, {"Items": [{"Id": f"i{n}", "Path": f"/mnt/films/x{n}.mkv"} for n in range(5)],
                         "TotalRecordCount": 10 ** 9}
        class Routes(dict):
            def get(self, key, default=None):
                if isinstance(key, str) and key.startswith("/Items?"):
                    return endless
                return dict.get(self, key, default)
        fake = self.fake(Routes({"/Library/VirtualFolders": (200, FOLDERS[:1])}))
        with patch.object(a, "EMBY_PAGE", 5), patch.object(a, "EMBY_MAX_PAGES", 4):
            a.fetch("emby", EMBY, target("movie", "/movies/x.mkv", "/movies"), later())
        self.assertEqual(sum(p.startswith("/Items?") for p in fake.paths()), 4)

    def test_permission_and_clear(self):
        routes = self.routes()
        fake = self.fake(routes)
        a.fetch("emby", EMBY, target("movie", "/movies/A (2000)/A.mkv", "/movies"), later())
        a.clear()
        a.fetch("emby", EMBY, target("movie", "/movies/A (2000)/A.mkv", "/movies"), later())
        self.assertEqual(fake.paths().count("/Library/VirtualFolders"), 2)
        routes[emby_img("m1")] = (403, b"")
        with self.assertRaises(PermissionError):
            a.fetch("emby", EMBY, target("movie", "/movies/A (2000)/A.mkv", "/movies"), later())

    def test_key_change_invalidates_index(self):
        fake = self.fake(self.routes())
        a.fetch("emby", EMBY, target("movie", "/movies/A (2000)/A.mkv", "/movies"), later())
        a.fetch("emby", dict(EMBY, key="other"), target("movie", "/movies/A (2000)/A.mkv", "/movies"), later())
        self.assertEqual(fake.paths().count("/Library/VirtualFolders"), 2)

    def test_windows_style_provider_paths(self):
        cfg = dict(EMBY, roots={"/movies": "D:\\Films"})
        routes = {"/Library/VirtualFolders": (200, [{"ItemId": "f1", "Locations": ["d:\\films"]}])}
        routes.update([emby_items("f1", "Movie", [{"Id": "w1", "Path": "D:\\Films\\A\\A.MKV"}])])
        routes[emby_img("w1")] = (200, WEBP)
        self.fake(routes)
        self.assertEqual(a.fetch("emby", cfg, target("movie", "/movies/A/A.mkv", "/movies"), later()), WEBP)


class TargetValidationTest(ProviderCase):
    def test_rejects_bad_targets(self):
        self.fake({})
        bad = [target("movie", "/movies/../etc/passwd", "/movies"),
               target("movie", "/other/A.mkv", "/movies"),
               target("movie", "/movies/A.mkv", "/nope"),
               target("movie", "movies/A.mkv", "/movies"),
               target("movie", "/movies/A\x00.mkv", "/movies"),
               target("movie", "/moviesX/A.mkv", "/movies"),
               target("bogus", "/movies/A.mkv", "/movies"),
               target("season", "/tv/S", "/tv", season=True),
               target("episode", "/tv/S/e.mkv", "/tv", episode=-1),
               target("movie", "/movies/A.mkv", "/movies", tmdb="5")]
        for t in bad:
            with self.subTest(t=t), self.assertRaises(ValueError):
                a.fetch("emby", EMBY, t, later())
        for args in (("plex", EMBY), ("emby", dict(EMBY, key="")), ("emby", dict(EMBY, key="a\r\nb")),
                     ("emby", dict(EMBY, url="http://127.0.0.1"))):
            with self.subTest(args=args[0]), self.assertRaises(ValueError):
                a.fetch(args[0], args[1], target("movie", "/movies/A.mkv", "/movies"), later())
        with self.assertRaises(ValueError):
            a.fetch("emby", EMBY, target("movie", "/movies/A.mkv", "/movies"), float("nan"))
        with self.assertRaises(TimeoutError):
            a.fetch("emby", EMBY, target("movie", "/movies/A.mkv", "/movies"), time.monotonic() - 1)


RADARR = {"url": "http://192.168.1.6:7878/radarr", "key": SECRET, "roots": {"/movies": "/movies-r"}}
SONARR = {"url": "http://192.168.1.7:8989", "key": SECRET, "roots": {"/tv": "/tv-s"}}


class ArrTest(ProviderCase):
    def test_radarr_by_tmdb_query_verified_by_path(self):
        movie = {"id": 7, "path": "/movies-r/A (2000)", "movieFile": {"path": "/movies-r/A (2000)/A.mkv"}}
        fake = self.fake({"/radarr/api/v3/movie?tmdbId=55": (200, [movie]),
                          "/radarr/api/v3/mediacover/7/poster.jpg": (200, JPEG)})
        t = target("movie", "/movies/A (2000)/A.mkv", "/movies", tmdb=55)
        self.assertEqual(a.fetch("radarr", RADARR, t, later()), JPEG)
        self.assertNotIn("/radarr/api/v3/movie", fake.paths())  # no full list needed
        self.assertTrue(all(c["headers"].get("X-Api-Key") == SECRET for c in fake.calls))

    def test_radarr_tmdb_mismatch_falls_back_to_index(self):
        wrong = {"id": 8, "path": "/movies-r/Other", "movieFile": {"path": "/movies-r/Other/O.mkv"}}
        right = {"id": 9, "path": "/movies-r/A (2000)", "movieFile": {"relativePath":"A.mkv"}}
        fake = self.fake({"/radarr/api/v3/movie?tmdbId=55": (200, [wrong]),
                          "/radarr/api/v3/movie": (200, [wrong, right, {"id": True, "path": "/movies-r/X"}]),
                          "/radarr/api/v3/mediacover/9/poster.jpg": (200, PNG)})
        t = target("movie", "/movies/A (2000)/A.mkv", "/movies", tmdb=55)
        self.assertEqual(a.fetch("radarr", RADARR, t, later()), PNG)
        a.fetch("radarr", RADARR, target("movie", "/movies/Other/O.mkv", "/movies"), later())
        self.assertEqual(fake.paths().count("/radarr/api/v3/movie"), 1)
        self.assertEqual(a.fetch("radarr", RADARR, target("series", "/movies/A (2000)", "/movies"), later()), b"")

    def test_index_json_limit(self):
        self.fake({"/radarr/api/v3/movie": (200, b"[" + b" " * 100 + b"]")})
        with patch.object(a, "INDEX_JSON_LIMIT", 50), self.assertRaises(OSError):
            a.fetch("radarr", RADARR, target("movie", "/movies/A/A.mkv", "/movies"), later())

    def test_sonarr_series_and_local_season_only(self):
        series = [{"id": 3, "path": "/tv-s/Show"}]
        detail = {"id": 3, "seasons": [
            {"seasonNumber": 1, "images": [{"coverType": "poster", "url": "https://evil.example/p.jpg",
                                            "remoteUrl": "https://evil.example/p.jpg"}]},
            {"seasonNumber": 2, "images": [{"coverType": "poster", "url": "/MediaCover/3/season-2-poster.jpg?lastWrite=1"}]},
            {"seasonNumber": 3, "images": [{"coverType": "poster", "url": "/MediaCover/4/../../x.jpg"}]}]}
        fake = self.fake({"/api/v3/series": (200, series), "/api/v3/series/3": (200, detail),
                          "/api/v3/mediacover/3/poster.jpg": (200, JPEG),
                          "/api/v3/mediacover/3/season-2-poster.jpg": (200, PNG)})
        self.assertEqual(a.fetch("sonarr", SONARR, target("series", "/tv/Show", "/tv"), later()), JPEG)
        self.assertEqual(a.fetch("sonarr", SONARR, target("season", "/tv/Show", "/tv", season=2), later()), PNG)
        self.assertEqual(a.fetch("sonarr", SONARR, target("season", "/tv/Show", "/tv", season=1), later()), b"")
        self.assertEqual(a.fetch("sonarr", SONARR, target("season", "/tv/Show", "/tv", season=3), later()), b"")
        self.assertEqual(a.fetch("sonarr", SONARR, target("episode", "/tv/Show/e.mkv", "/tv", season=1, episode=1), later()), b"")
        self.assertTrue(all(c["host"] == "192.168.1.7" for c in fake.calls))
        self.assertEqual(fake.paths().count("/api/v3/series"), 1)

    def test_arr_identity(self):
        self.fake({"/radarr/api/v3/system/status": (200, {"appName": "Radarr", "version": "5"}),
                   "/api/v3/system/status": (200, {"appName": "Radarr"})})
        self.assertTrue(a.test_connection("radarr", RADARR, later()))
        self.assertFalse(a.test_connection("sonarr", SONARR, later()))


TMDB = {"key": SECRET, "language": "sv"}


class TmdbTest(ProviderCase):
    def test_movie_language_preference_and_no_token_to_cdn(self):
        posters = [{"file_path": "/en.jpg", "iso_639_1": "en", "vote_average": 9},
                   {"file_path": "/sv1.jpg", "iso_639_1": "sv", "vote_average": 5},
                   {"file_path": "/sv2.jpg", "iso_639_1": "sv", "vote_average": 6},
                   {"file_path": "/../../x.jpg", "iso_639_1": "sv", "vote_average": 99}]
        fake = self.fake({("api.themoviedb.org", "/3/movie/603/images?include_image_language=sv%2Cen%2Cnull"):
                          (200, {"posters": posters}),
                          ("image.tmdb.org", "/t/p/w780/sv2.jpg"): (200, JPEG)})
        self.assertEqual(a.fetch("tmdb", TMDB, target("movie", "/movies/x.mkv", "/movies", tmdb=603), later()), JPEG)
        api, cdn = fake.calls
        self.assertEqual(api["headers"]["Authorization"], f"Bearer {SECRET}")
        self.assertTrue(api["public_only"] and cdn["public_only"])
        self.assertEqual(cdn["headers"], {"Accept": "image/*"})
        self.assertEqual(cdn["host"], "image.tmdb.org")

    def test_imdb_find_series_season_episode(self):
        fake = self.fake({
            "/3/find/tt0000042?external_source=imdb_id": (200, {"tv_results": [{"id": 77}], "movie_results": []}),
            "/3/tv/77/season/2/images?include_image_language=sv%2Cen%2Cnull": (200, {"posters": [{"file_path": "/s.png", "iso_639_1": None}]}),
            "/3/tv/77/season/2/episode/3/images?include_image_language=sv%2Cen%2Cnull": (200, {"stills": [{"file_path": "/e.webp", "iso_639_1": None}]}),
            "/t/p/w780/s.png": (200, PNG), "/t/p/w780/e.webp": (200, WEBP)})
        self.assertEqual(a.fetch("tmdb", TMDB, target("season", "/tv/S", "/tv", season=2, imdb=42), later()), PNG)
        self.assertEqual(a.fetch("tmdb", TMDB, target("episode", "/tv/S/e.mkv", "/tv", season=2, episode=3, imdb=42), later()), WEBP)
        self.assertEqual(a.fetch("tmdb", TMDB, target("movie", "/m/x.mkv", "/m", imdb=42), later()), b"")
        self.assertTrue(all("query=" not in p and "/search/" not in p for p in fake.paths()))

    def test_no_ids_extra_and_missing(self):
        fake = self.fake({})
        self.assertEqual(a.fetch("tmdb", TMDB, target("movie", "/m/x.mkv", "/m"), later()), b"")
        self.assertEqual(a.fetch("tmdb", TMDB, target("extra", "/e/x.mkv", "/e", tmdb=5), later()), b"")
        self.assertEqual(fake.calls, [])
        self.assertEqual(a.fetch("tmdb", TMDB, target("series", "/t/S", "/t", tmdb=5), later()), b"")
        self.assertEqual(len(fake.calls), 1)

    def test_identity_and_auth(self):
        self.fake({"/3/authentication": (200, {"success": True})})
        self.assertTrue(a.test_connection("tmdb", TMDB, later()))
        self.fake({"/3/authentication": (401, b"")})
        with self.assertRaises(PermissionError) as ctx:
            a.test_connection("tmdb", TMDB, later())
        self.assertNotIn(SECRET, str(ctx.exception))
        with self.assertRaises(ValueError):
            a.fetch("tmdb", dict(TMDB, language="sv;DROP"), target("movie", "/m/x", "/m", tmdb=1), later())


class CacheTest(ProviderCase):
    def test_concurrent_cards_build_index_once(self):
        gate = threading.Event()
        def slow_list():
            gate.wait(2)
            return 200, [{"id": 1, "path": "/tv-s/Show"}]
        fake = self.fake({"/api/v3/series": slow_list, "/api/v3/mediacover/1/poster.jpg": (200, JPEG)})
        results = []
        threads = [threading.Thread(target=lambda: results.append(
            a.fetch("sonarr", SONARR, target("series", "/tv/Show", "/tv"), later()))) for _ in range(5)]
        for th in threads:
            th.start()
        time.sleep(0.1)
        gate.set()
        for th in threads:
            th.join(5)
        self.assertEqual(results, [JPEG] * 5)
        self.assertEqual(fake.paths().count("/api/v3/series"), 1)

    def test_failed_build_not_cached_and_lru_bound(self):
        routes = {"/api/v3/series": (500, b"")}
        fake = self.fake(routes)
        with self.assertRaises(OSError):
            a.fetch("sonarr", SONARR, target("series", "/tv/Show", "/tv"), later())
        routes["/api/v3/series"] = (200, [])
        self.assertEqual(a.fetch("sonarr", SONARR, target("series", "/tv/Show", "/tv"), later()), b"")
        self.assertEqual(fake.paths().count("/api/v3/series"), 2)
        with patch.object(a, "INDEX_MAX", 2):
            for n in range(4):
                a.fetch("sonarr", dict(SONARR, key=f"k{n}"), target("series", "/tv/Show", "/tv"), later())
            self.assertLessEqual(len(a._INDEX), 2)

    def test_ttl_expiry(self):
        fake = self.fake({"/api/v3/series": (200, [])})
        t = target("series", "/tv/Show", "/tv")
        a.fetch("sonarr", SONARR, t, later())
        with patch.object(a, "INDEX_TTL", 0.0):
            a.fetch("sonarr", SONARR, t, later())
        self.assertEqual(fake.paths().count("/api/v3/series"), 2)


if __name__ == "__main__":
    unittest.main()
