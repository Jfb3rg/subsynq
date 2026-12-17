import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import artwork as art
import artwork_settings as settings
import artwork_sources as sources


class LibraryArtwork(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root/'index.db'
        self.folder = self.root/'Film'
        self.folder.mkdir()
        self.file = self.folder/'Film.mkv'
        self.movie = dict(path=str(self.file),kind='movie')
        self.options = settings.load(self.root)
        art.clear()
        self.addCleanup(art.clear)
        self.scan(self.movie)

    def scan(self,*items):
        db = sqlite3.connect(self.db)
        try:
            db.execute('create table if not exists metadata (key text primary key, value text)')
            db.execute('insert or replace into metadata values (?,?)',('library_scan', json.dumps(dict(items=items))))
            db.commit()
        finally:
            db.close()

    def get(self,level='movie',key=None,kind='movie',**kwargs):
        return art.get(self.db,[self.root],lambda m:('Show',''),self.options,kind,level,
                       key or art.media_key(str(self.file)),'small',lambda:False,**kwargs)

    def test_local_priority_cache_invalidation_and_no_video(self):
        poster = self.folder/'poster.jpg'
        poster.write_bytes(b'folder')
        own = self.folder/'Film-poster.jpg'
        own.write_bytes(b'file')
        with patch.object(art,'normalize',side_effect=lambda raw,*a:raw),\
             patch.object(art.extra_preview,'thumbnail',side_effect=AssertionError):
            self.assertEqual(self.get(),('local',b'file'))
            own.unlink()
            with patch.object(art,'read_sidecar',side_effect=AssertionError):
                self.assertEqual(self.get(),('local',b'file'))
            self.assertEqual(self.get(refresh=True),('local',b'folder'))
            self.scan()
            with self.assertRaises(ValueError):
                self.get()

    def test_malformed_config_hides_episodes(self):
        (self.root/'artwork.json').write_text('{}')
        options = settings.load(self.root)
        self.assertTrue(options['shield'])
        self.assertFalse(options['providers'])

    def test_duplicate_tmdb_or_conflicting_id_is_not_used(self):
        for choices in ([{'id':2},{'id':3}],[{'id':3}]):
            with patch.object(sources,'_json',return_value={'movie_results':choices}) as query:
                result = sources._tmdb_fetch(None,{},dict(level='movie',imdb=5,tmdb=2),time.monotonic()+2)
                self.assertEqual(result,b'')
                self.assertEqual(query.call_count,1)

    def test_duplicates_and_shared_folder_no_guess(self):
        self.scan(self.movie,dict(path=str(self.folder/'Film.mp4'),kind='movie'))
        self.options['video'] = False
        with patch.object(art,'read_sidecar',side_effect=AssertionError):
            self.assertEqual(self.get(),('none',b''))
        with self.assertRaises(ValueError):
            self.get(kind='media')
        with self.assertRaises(ValueError):
            self.get(key='../Film')

    def test_oversize_and_symlinks(self):
        target = self.folder/'poster.jpg'
        target.write_bytes(b'0123456789')
        link = self.root/'link'
        link.symlink_to(self.folder)
        (self.folder/'folder.png').symlink_to(target)
        for file in (link/'poster.jpg', self.folder/'folder.png'):
            self.assertEqual(art.read_sidecar(self.root,file,12),b'')
        self.assertEqual(art.read_sidecar(self.root,target,4),b'')

    def episode(self):
        return dict(kind='episode',path=str(self.root/'Show/Season 1/S01E02.mkv'),
                    season_number=1,episode_number=2,season='S01')

    def test_shield_before_cache_and_unfiltered_group(self):
        ep = self.episode()
        self.scan(ep)
        with patch.object(art.extra_preview,'thumbnail',return_value=b'frame') as thumb:
            key = art.media_key(ep['path'])
            self.assertEqual(self.get('episode',key,'episode')[0],'video')
            self.options['shield'] = True
            self.assertEqual(self.get('episode',key,'episode'),('hidden',b''))
            self.assertEqual(thumb.call_count,1)
        self.scan(ep,dict(ep,path=str(self.root/'More/Show/Season 1/S01E02.mkv')))
        with self.assertRaises(ValueError):
            self.get('series',art.group_key('series','Show'),'episode')

    def test_season_prefers_specific_then_series(self):
        self.scan(self.episode())
        show = self.root/'Show'
        show.mkdir()
        (show/'poster.png').write_bytes(b'show')
        key = art.group_key('season','Show','S01')
        with patch.object(art,'normalize',side_effect=lambda raw,*a:raw):
            self.assertEqual(self.get('season',key,'episode'),('series-local',b'show'))
            (show/'season01-poster.jpg').write_bytes(b'season')
            self.assertEqual(self.get('season',key,'episode',refresh=True),('local',b'season'))

    def test_network_opt_in_priority_and_conflict(self):
        self.options.update(video=False,local=False)
        with patch.object(sources,'fetch',return_value=b'poster') as fetch,\
             patch.object(art,'normalize',side_effect=lambda raw,*a:raw):
            self.assertEqual(self.get(),('none',b''))
            fetch.assert_not_called()
            self.options['providers']['radarr'] = dict(enabled=True, roots={str(self.root):'/films'})
            self.file.with_suffix('.nfo').write_text('<tmdbid>23</tmdbid>')
            (self.folder/'movie.nfo').write_text('<tmdbid>34</tmdbid>')
            self.assertEqual(self.get(refresh=True),('none',b''))
            fetch.assert_not_called()
            (self.folder/'movie.nfo').unlink()
            self.assertEqual(self.get(refresh=True),('radarr',b'poster'))
            self.assertEqual(fetch.call_args.args[2]['tmdb'],23)

    def test_bad_item_does_not_disable_source(self):
        self.options.update(video=False,local=False)
        self.options['providers']['emby'] = dict(enabled=True,roots={str(self.root):'/films'})
        self.file.with_suffix('.nfo').write_text('<tmdbid>²</tmdbid>')
        with patch.object(sources,'fetch',side_effect=ValueError) as fetch:
            self.assertEqual(self.get(),('none',b''))
            self.assertIsNone(fetch.call_args.args[2]['tmdb'])
            self.assertFalse(art._cooldown)

    def test_mapping_and_ambiguous_index(self):
        m = sources._Mapped('/movies','c:/movies','c:/movies/a/x.mkv',True)
        item = {'path':'C:/Movies/A','id':5,'movieFile':{'relativePath':'X.mkv'}}
        t = dict(unique=True,tmdb=None,imdb=None)
        for entries in ([item,dict(item,id=6)],[dict(item,movieFile={'relativePath':'other.mkv'})]):
            self.assertIsNone(sources._radarr_match(sources._arr_paths(entries,m,True),m,t))
        self.assertEqual(sources._radarr_match(sources._arr_paths([item],m,True),m,t),5)

    def test_saved_key_not_available_without_login(self):
        form = dict(provider='tmdb',enabled='1',action='save',revision='initial',key='test')
        with self.assertRaises(ValueError):
            settings.change(self.root,form,True)
        form['consent']='1'
        settings.change(self.root,form,True)
        self.assertFalse(settings.load(self.root,False)['providers'])
        with self.assertRaises(ValueError):
            settings.change(self.root,form,True)

    @unittest.skipUnless(shutil.which('ffmpeg'),'ffmpeg unavailable')
    def test_real_decode_and_reencode(self):
        raw = subprocess.check_output(['ffmpeg','-v','error','-f','lavfi','-i','color=blue:s=80x120',
               '-frames:v','1','-c:v','png','-threads','1','-f','image2pipe','pipe:1'])
        (self.folder/'poster.png').write_bytes(raw)
        source,image = self.get()
        self.assertEqual(source,'local')
        self.assertTrue(image.startswith(b'\xff\xd8'))
        self.assertEqual(art.normalize(b'<svg/>','small',False,time.monotonic()+1),b'')
