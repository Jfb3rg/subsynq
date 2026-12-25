import os
import re
import unicodedata
from pathlib import Path

MEDIA_ROOTS = (Path('/movies'), Path('/tv'), Path('/extra'))
VIDEO_SUFFIXES = {'.mkv', '.mp4', '.avi', '.m4v', '.mov', '.ts', '.webm'}
PREVIEW_SUFFIX = re.compile(r'\.preview\.(?:ai\.(?:sv|en)|(?:sv|en)\.ai)\.srt$')


def isolated():
    return os.environ.get('SUBSYNQ_OUTPUT_MODE') == 'preview'


def subtitle_candidates(media, language='sv'):
    media = Path(media)
    if language not in ('sv', 'en'):
        raise ValueError('Ogiltigt undertextspråk.')
    if not isolated():
        return media.with_suffix(f'.ai.{language}.srt'), media.with_suffix(f'.{language}.ai.srt')
    if '..' in media.parts or not media.is_absolute():
        raise ValueError('Videon ligger utanför de anslutna biblioteken.')
    base = next((root for root in MEDIA_ROOTS if media.is_relative_to(root)), None)
    if base is None:
        raise ValueError('Videon ligger utanför de anslutna biblioteken.')
    # Keep the full filename including extension so MKV/MP4 with the same
    paths = (media.with_name(media.name+f'.preview.ai.{language}.srt'),
             media.with_name(media.name+f'.preview.{language}.ai.srt'))
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
            raise ValueError('Undertextens resultatväg är en otillåten länk.')
    return paths


def name_key(name):
    return unicodedata.normalize('NFC', unicodedata.normalize('NFC', str(name)).casefold())


class NameIndex:

    def __init__(self, names, suffixes=()):
        self.exact, self.stems = {}, {}
        for position, name in enumerate(names):
            key = name_key(name)
            self.exact.setdefault(key, []).append((position, name))
            if Path(key).suffix in suffixes:
                dot = key.find('.')
                while dot >= 0:
                    self.stems.setdefault(key[:dot], []).append(name)
                    dot = key.find('.', dot + 1)

    @classmethod
    def of_folder(cls, folder, suffixes=()):
        with os.scandir(folder) as listing:
            return cls(sorted(entry.name for entry in listing), suffixes)

    def beside(self, media):
        return self.stems.get(name_key(media.stem), [])

    def targets(self, media, language='sv'):
        if not self.exact:
            return []
        keys = {name_key(path.name) for path in subtitle_candidates(media, language)}
        return [name for _, name in sorted(hit for key in keys for hit in self.exact.get(key, ()))]


def existing_targets(media, language='sv', index=None):
    media = Path(media)
    wanted = {name_key(path.name): index for index, path in enumerate(subtitle_candidates(media, language))}
    if index is not None:
        found = index.targets(media, language)
    else:
        try:
            with os.scandir(media.parent) as listing:
                found = [entry.name for entry in listing if name_key(entry.name) in wanted]
        except FileNotFoundError:
            return []
    return [media.with_name(name) for name in sorted(found, key=lambda name: (wanted[name_key(name)], name))]


def is_target(path, media, language='sv'):
    path, media = Path(path), Path(media)
    return path.parent == media.parent and name_key(path.name) in {
        name_key(candidate.name) for candidate in subtitle_candidates(media, language)}


def preview_media_for_subtitle(path):
    path = Path(path)
    if path.is_symlink() or not PREVIEW_SUFFIX.search(path.name):
        return None
    media = path.with_name(PREVIEW_SUFFIX.sub('', path.name))
    if media.suffix.lower() not in VIDEO_SUFFIXES or media.is_symlink() or not media.is_file():
        return None
    return media


def refresh_output_status(item, index=None):
    if not isolated():
        return item
    for language in ('sv', 'en'):
        existing = next((p for p in existing_targets(item['path'], language, index) if p.is_file()), None)
        item[f'ai_{language}_exists'] = existing is not None
        item[f'ai_{language}_path'] = str(existing) if existing else None
    return item


def ambiguous_target(media, *, full_name=None):
    media = Path(media)
    if full_name is None:
        full_name = isolated()
    if full_name:
        return False
    return any(p.name != media.name and p.suffix.lower() in VIDEO_SUFFIXES
               and name_key(p.stem) == name_key(media.stem) and p.is_file()
               for p in media.parent.iterdir())
