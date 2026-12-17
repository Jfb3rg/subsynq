"""Image preferences and credentials, separate from webhook and cloud settings."""
from base64 import b64encode
from html import escape
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

import artwork
import artwork_sources

_ORDER = ('local','emby','radarr','sonarr','tmdb')
_ROOTS = {'emby':('/movies','/tv','/extra'), 'radarr':('/movies',), 'sonarr':('/tv',), 'tmdb':()}
_PREFIX = {('emby','/movies'):'emby_movies_root_prefix',('emby','/tv'):'emby_tv_root_prefix',
           ('radarr','/movies'):'radarr_root_prefix',('sonarr','/tv'):'sonarr_root_prefix'}
_lock = threading.Lock()
# Approved short logo from https://www.themoviedb.org/about/logos-attribution
_LOGO = b64encode(Path(__file__).with_name('tmdb.svg').read_bytes()).decode()


def load(config, protected=True):
    try:
        options = json.loads((config/'artwork.json').read_text(encoding='utf-8'))
        if (not isinstance(options,dict) or not isinstance(options.get('version'),str)
            or not isinstance(options.get('providers'),dict)
            or not all(isinstance(options.get(k),bool) for k in ('local','video','shield'))
            or sorted(options.get('order',[])) != sorted(_ORDER)):
            raise ValueError()
        for name, cfg in options['providers'].items():
            if (name not in _ROOTS or not isinstance(cfg,dict) or not isinstance(cfg.get('roots'),dict)
                or not isinstance(cfg.get('enabled'),bool)
                or not all(isinstance(cfg.get(k),str) for k in ('key','url','language'))):
                raise ValueError()
    except FileNotFoundError:
        options = dict(local=True,video=True,shield=False,order=list(_ORDER),providers={},version='initial')
    except (TypeError,ValueError,OSError,RecursionError):
        # Do not silently drop spoiler protection after a configuration error.
        options = dict(local=False,video=False,shield=True,order=list(_ORDER),providers={},version='invalid')
    if not protected:
        options = dict(options,providers={},version=options['version']+'-offline')
    return options


def _write(config, data):
    data['version'] = secrets.token_hex(12)
    with tempfile.NamedTemporaryFile(dir=config, mode='w', encoding='utf-8',delete=False) as out:
        try:
            json.dump(data,out,ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name,config/'artwork.json')
        finally:
            Path(out.name).unlink(missing_ok=True)
    artwork.clear()


def change(config, form, protected):
    name = form.get('provider','')
    action = form.get('action','')
    with _lock:
        data = load(config)
        if data['version'] == 'invalid' or form.get('revision') != data['version']:
            raise ValueError()
        if action=='preferences':
            for key in ('local','video','shield'):
                data[key] = form.get(key)=='1'
        elif action in ('up','down') and name in _ORDER:
            order = data['order']
            index = order.index(name)
            to = index + (-1 if action=='up' else 1)
            if not 0 <= to < len(order):
                raise ValueError()
            order.insert(to,order.pop(index))
        elif name in _ROOTS and protected and action=='disconnect':
            data['providers'].pop(name,None)
        elif name in _ROOTS and protected and action in ('save','test'):
            old = data['providers'].get(name,{})
            url = '' if name=='tmdb' else artwork_sources.validate_url(form.get('url','').strip())
            key = form.get('key','').strip()
            if not key and old.get('url')==url:
                key = old.get('key','')
            if not key or len(key)>4096 or not key.isascii() or not key.isprintable() or ' ' in key:
                raise ValueError()
            if name=='tmdb' and form.get('consent')!='1':
                raise ValueError()
            roots = {}
            for root in _ROOTS[name]:
                prefix = form.get('root'+root,'').strip().replace('\\','/')
                if not prefix:
                    continue
                if len(prefix)>512 or '..' in prefix.split('/') or not prefix.isprintable() or '://' in prefix:
                    raise ValueError()
                roots[root]=prefix
            if name!='tmdb' and not roots:
                raise ValueError()
            lang = form.get('language','sv')
            if lang not in ('sv','en'):
                raise ValueError()
            settings = dict(enabled=form.get('enabled')=='1',url=url,key=key,roots=roots,language=lang)
            if action=='test':
                return 'ok' if artwork_sources.test_connection(name,settings,time.monotonic()+5) else 'failed'
            data['providers'][name]=settings
        else:
            raise ValueError()
        _write(config,data)
    return 'saved'


def render(config, token, protected, prefixes, lang, result):
    data = load(config)
    def tr(sv,en):
        return en if lang=='en' else sv
    def hidden(name,value):
        return f"<input type='hidden' name='{name}' value='{escape(value,quote=True)}'>"
    def start(name=''):
        return ("<form method='post' action='/settings/artwork' autocomplete='off'>"
                +hidden('token',token)+hidden('revision',data['version'])+hidden('provider',name))
    def check(key,label,active):
        return (f"<label class='art-check'><input type='checkbox' name='{key}' value='1'"
                + (' checked' if active else '')+'>'+label+'</label>')
    def button(action,label,disabled=False):
        return f"<button type='submit' name='action' value='{action}'"+(' disabled' if disabled else '')+'>'+label+'</button>'
    def field(name,label,value='',placeholder='',kind='text'):
        return (f"<label>{label}<input type='{kind}' name='{name}' autocomplete='new-password' "
                f"value='{escape(value,quote=True)}' placeholder='{escape(placeholder,quote=True)}'></label>")
    names = dict(local=tr('Lokala bilder','Local images'),emby='Emby',radarr='Radarr',sonarr='Sonarr',tmdb='TMDB')
    messages = {'ok':tr('Anslutningen fungerar.','Connection successful.'),
                'failed':tr('Ingen kontakt. Kontrollera adress, åtkomst och nyckel.','Check address, access and key.'),
                'invalid':tr('Kontrollera fälten. Ny adress kräver ny nyckel.','Check your entries. A new address requires a new key.'),
                'saved':tr('Bildvalet har sparats.','Image preferences saved.')}
    parts = ["<section id='artwork' class='card art-settings'><h2>"+tr('Omslag','Artwork')+"</h2>",
             '<p class="muted">'+tr('Första säkra träff används. Endast synliga bilder hämtas. Bilder sparas bara i minnet.',
                                   'First verified match wins. Only visible images are fetched and kept in memory.')+'</p>']
    if result in messages:
        parts.append("<p role='status'>"+messages[result]+"</p>")
    parts.append(start()+check('local',names['local'],data['local'])+
                 check('video',tr('Använd videobild om omslag saknas','Use video frame as fallback'),data['video'])+
                 check('shield',tr('Dölj avsnittsbilder','Hide episode pictures'),data['shield'])+
                 button('preferences',tr('Spara bildval','Save preferences'))+'</form>')
    parts.append('<h3>'+tr('Prioritet','Priority')+'</h3>')
    if not protected:
        parts.append("<p class='muted'>"+tr('Aktivera lösenord under Säkerhet för att använda nätkällor.','Set a password under Security to use network sources.')+"</p>")
    else:
        parts.append('<p class="muted">'+tr('Ange bara egna, betrodda servrar och mappar för detta bibliotek. Använd HTTPS där det går. HTTP skickar nyckeln i klartext. Lämna en rotmapp tom för att hoppa över den.',
            'Use only trusted servers and folders belonging to this library. Prefer HTTPS. HTTP sends the key in clear text. Leave a root blank to skip it.')+'</p>')
    for i,name in enumerate(data['order']):
        current = data['providers'].get(name,{})
        active = data['local'] if name=='local' else current.get('enabled') and protected
        state = tr('På','On') if active else tr('Av','Off')
        parts.append("<div class='art-provider'><div class='art-order'><strong>"+str(i+1)+'. '+names[name]+'</strong>'
                     +f"<span class='muted'>{state}</span>"+start(name)
                     +button('up',tr('Upp','Up'),i==0)+button('down',tr('Ned','Down'),i==len(_ORDER)-1)+'</form></div>')
        if name!='local' and protected:
            description = dict(emby=tr('Filmer, serier, säsonger, avsnitt och egna klipp','Films, series, seasons, episodes and clips'),
                               radarr=tr('Filmer','Movies'),sonarr=tr('Serier och säsonger','Series and seasons'),
                               tmdb=tr('Extern tjänst · endast bekräftade id:n','External service · verified IDs only'))
            parts.append('<details><summary>'+description[name]+' · '+tr('Anslutning','Connection')+'</summary>'
                         +start(name)+check('enabled',tr('Använd bildkälla','Use provider'),bool(active)))
            if name!='tmdb':
                parts.append(field('url',tr('Serveradress','Server URL'),current.get('url',''),'https://…'))
            hint = tr('Sparad · lämna tom för att behålla','Saved · leave blank to keep') if current.get('key') else ''
            parts.append(field('key','API Read Access Token' if name=='tmdb' else tr('API-nyckel','API key'),'',hint,'password'))
            for root in _ROOTS[name]:
                value = current.get('roots',{}).get(root,'') if current else prefixes.get(_PREFIX.get((name,root)), '') or root
                parts.append(field('root'+root,tr('Källans rot för ','Source root for ')+root,value))
            if name=='tmdb':
                parts.append("<label>"+tr('Bildspråk','Artwork language')+"<select name='language'>"+
                             ''.join(f"<option value='{code}'"+(' selected' if current.get('language','sv')==code else '')+'>'+text+'</option>'
                                     for code,text in [('sv','Svenska'),('en','English')])+'</select></label>')
                parts.append(check('consent',tr('Jag godkänner att TMDB ser serverns IP, medie-id, språk och eventuella avsnittsnummer. Inga filnamn skickas.',
                                               'Allow TMDB to see the server IP, media IDs, language and episode numbers. No file names are sent.'),bool(current)))
            parts.append(button('test',tr('Testa anslutning','Test connection'))+button('save',tr('Spara','Save'))
                         +f"<output class='muted' aria-live='polite' data-good='{messages['ok']}' data-bad='{messages['failed']}'></output></form>")
            if current:
                parts.append(start(name)+button('disconnect',tr('Koppla från och ta bort nyckeln','Disconnect and forget key'))+'</form>')
            parts.append('</details>')
        parts.append('</div>')
    parts.append("<details><summary>"+tr('Om bildkällorna','About artwork sources')+"</summary>"
                 f"<img alt='TMDB' width='104' src='data:image/svg+xml;base64,{_LOGO}'>"
                 "<p>This product uses the TMDB API but is not endorsed or certified by TMDB.</p>"
                 "<a href='https://developer.themoviedb.org/docs/faq' rel='noreferrer'>"+tr('Villkor och licens för TMDB','TMDB terms and licensing')+"</a></details></section>")
    return ''.join(parts)
