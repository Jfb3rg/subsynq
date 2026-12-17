import os
import re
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


def preview_media_for_subtitle(path):
    path = Path(path)
    if path.is_symlink() or not PREVIEW_SUFFIX.search(path.name):
        return None
    media = path.with_name(PREVIEW_SUFFIX.sub('', path.name))
    if media.suffix.lower() not in VIDEO_SUFFIXES or media.is_symlink() or not media.is_file():
        return None
    return media


def refresh_output_status(item):
    if not isolated():
        return item
    for language in ('sv', 'en'):
        existing = next((p for p in subtitle_candidates(item['path'], language) if p.is_file()), None)
        item[f'ai_{language}_exists'] = existing is not None
        item[f'ai_{language}_path'] = str(existing) if existing else None
    return item
