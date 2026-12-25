import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path

import subtitle_publication as publication
from subtitle_layout import relayout_srt

VERSION = 2
BATCH_ID = re.compile(r"\d{8}-\d{6}(?:-\d+)?")


@contextlib.contextmanager
def guard(trash_dir):
    trash_dir = Path(trash_dir)
    trash_dir.mkdir(parents=True, exist_ok=True)
    with publication.locked(trash_dir):
        yield trash_dir


def write_manifest(batch, files, **extra):
    from subtitle_cleanup import write_atomically
    write_atomically(Path(batch) / "manifest.json", json.dumps({"version": VERSION, "files": files, **extra}), durable=True)


def read_manifest(batch):
    batch = Path(batch)
    try:
        data = json.loads(publication.read_file(batch / "manifest.json"))
        if (not isinstance(data, dict) or not isinstance(data.get('files'), list)
                or data.get('state') not in (None,'copying','moving','emptying')):
            return None
        for entry in data["files"]:
            original, trashed = Path(entry["original"]), Path(entry["trashed"])
            inside = trashed.relative_to(batch).parts
            # <batch>/<library folder>/<path below it> must be the tail of the original path.
            if (not inside or ".." in trashed.parts or ".." in original.parts or not original.is_absolute()
                    or original.parts[-len(inside):] != inside
                    or not trashed.resolve().is_relative_to(batch.resolve()) or trashed.is_symlink()):
                return None
            if 'held' in entry:
                held = Path(entry['held'])
                if (held.parent != original.parent or not re.fullmatch(r'\.subsynq-[0-9a-f]{32}\.held',held.name)
                        or held.is_symlink() or not entry.get('sha256') or not entry.get('identity')):
                    return None
            if 'exchange' in entry and not (isinstance(entry['exchange'], dict)
                                            and all(isinstance(entry['exchange'].get(key), str) for key in ('old', 'new'))):
                return None
        return data
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def _regular(path):
    try:
        return stat.S_ISREG(Path(path).lstat().st_mode)
    except FileNotFoundError:
        return False


def _sync(directory):
    publication._sync_parent(Path(directory) / "x")


def identity(path):
    info = Path(path).lstat()
    return [info.st_ino, info.st_size, info.st_mtime_ns]


def restore_name(entry):
    seed = hashlib.sha256((entry["trashed"] + "\0" + entry["original"]).encode()).hexdigest()[:32]
    return Path(entry["original"]).with_name(f".subsynq-{seed}.restore")


def store(source, destination, sha, top=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    part.unlink(missing_ok=True)
    shutil.copy2(source, part, follow_symlinks=False)
    fd = os.open(part, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if publication.digest(part) != sha:
        part.unlink()
        raise ValueError("Kopian i papperskorgen blev inte identisk. Originalet är kvar.")
    os.rename(part, destination)
    folder = destination.parent
    _sync(folder)
    while top is not None and folder != Path(top).parent:      # new folders of the batch must survive a power cut too
        folder = folder.parent
        _sync(folder)


def remove_original(source, held, sha):
    source.rename(held)
    _sync(source.parent)
    if publication.digest(held) != sha:
        publication._swap(held, source, False)
        raise ValueError("Undertexten ändrades under flytten. Den är kvar på sin plats.")
    held.unlink()
    _sync(source.parent)


def settle_entry(entry):
    original, trashed, held = Path(entry["original"]), Path(entry["trashed"]), Path(entry["held"])
    with contextlib.suppress(OSError):
        trashed.with_name(trashed.name + ".part").unlink()
    stored = _regular(trashed) and publication.digest(trashed) == entry["sha256"]
    if not original.parent.is_dir():
        if stored:
            raise OSError("Mappen för originalet är inte ansluten.")      # nothing is decided without the folder
        return False
    with publication.locked(original.parent):
        if publication._present(held):
            if stored and publication.digest(held) == entry["sha256"]:
                held.unlink()
                _sync(original.parent)
                return True
            if publication._present(original) and not os.path.samefile(held, original):
                raise ValueError(f"Flera versioner finns kvar. {held.name} bevaras.")
            publication.give_back(held, original)
        if not stored:
            if publication._present(trashed):
                raise ValueError("Kopian i papperskorgen avviker och bevaras.")
            return False
        if publication._present(original) and identity(original) == entry["identity"] \
                and publication.digest(original) == entry["sha256"]:
            trashed.unlink()      # the original never left: the move is undone, not half done
            return False
        return True


def exchange_folder(entry):
    return restore_name(entry).with_suffix(".swap")


def settle_exchange(entry):
    original, trashed, temporary = Path(entry["original"]), Path(entry["trashed"]), restore_name(entry)
    old, new = entry["exchange"]["old"], entry["exchange"]["new"]
    if publication._present(exchange_folder(entry)):
        publication._finish_link_swap(temporary, original)
    if not publication._present(temporary):
        if not publication._present(original) and publication.folder_empty(original.parent):
            raise OSError("Mappen för originalet är inte ansluten.")
        return
    if not _regular(temporary) or (publication._present(original) and not _regular(original)):
        raise ValueError(f"Oväntad filtyp vid filbyte. {temporary.name} bevaras.")
    staged, current = publication.digest(temporary), publication.digest(original)
    stored = identified(entry)
    swap = entry["exchange"]
    if "prior_inode" in swap:
        working = swap.get("working_inode")
        displaced = (current == new and original.lstat().st_ino == working
                     and temporary.lstat().st_ino == swap["prior_inode"])
        if not working or (temporary.lstat().st_ino != working and not displaced):
            raise ValueError(f"Arbetsfilen kan inte identifieras. {temporary.name} bevaras.")
    if current is None and staged == old:
        publication.give_back(temporary, original)
        return
    if not stored and staged != current:
        raise ValueError(f"Kopian i papperskorgen är inte bekräftad. {temporary.name} bevaras.")
    known = staged == current or (stored and (staged == new or staged == publication.digest(trashed)))
    if not known and staged == old and current == new:
        known = True      # the exchange was completed, only the displaced copy remained
    if not known and current == old:
        known = _unfinished(temporary, trashed, stored)
    if not known and current == new:
        # Someone wrote to the public file just before the exchange. Their version is the latest one.
        publication._swap(temporary, original, True)
        known = publication.digest(temporary) == new and publication.digest(original) == staged
    if not known:
        raise ValueError(f"Flera versioner finns kvar. {temporary.name} bevaras.")
    temporary.unlink()
    _sync(original.parent)


def _unfinished(temporary, trashed, stored):
    content = publication.read_file(temporary)
    if not content:
        return True
    if not stored:
        return False
    text = publication.read_file(trashed)
    try:
        laid_out = (relayout_srt(text.decode("utf-8-sig")) or "").encode()
    except (UnicodeDecodeError, ValueError):
        laid_out = b""
    return text.startswith(content) or laid_out.startswith(content)


def _settle_exchanges(batch, data):
    files, changed, unclear = [], False, False
    for entry in data["files"]:
        exchange, clean = entry.get("exchange"), {key: value for key, value in entry.items() if key != "exchange"}
        try:
            if not exchange and entry.get("rewrapped") and entry.get("sha256") and entry.get("written_sha") \
                    and publication._present(exchange_folder(entry)):
                exchange = {"old": entry["sha256"], "new": entry["written_sha"]}      # stopped before this journal existed
            if exchange:
                entry = dict(clean, exchange=exchange)
                with publication.locked(Path(entry["original"]).parent):
                    settle_exchange(entry)
                entry = clean
                changed = True
        except (OSError, ValueError):
            changed = changed or entry not in data["files"]      # a newly found one must protect its batch
            unclear = True
        files.append(entry)
    if changed:
        write_manifest(batch, files, **({"state": data["state"]} if data.get("state") else {}))
    return dict(data, files=files), unclear


def settle(trash_dir):
    waiting = []
    for batch in sorted(Path(trash_dir).iterdir()):
        if not BATCH_ID.fullmatch(batch.name) or batch.is_symlink() or not batch.is_dir():
            continue
        # No writer can own a temporary manifest under the trash lock.
        # Only discard our valid, unpublished metadata, never unlisted text.
        for temp in batch.glob('.manifest.json.????????.tmp'):
            if not _regular(temp):
                continue
            try:
                pending = json.loads(publication.read_file(temp))
                if (isinstance(pending, dict) and pending.get('version') == VERSION
                        and isinstance(pending.get('files'), list)):
                    temp.unlink()
            except (OSError, ValueError):
                pass
        data = read_manifest(batch)
        if data is None:
            # A stop can occur between removing the last metadata and
            # rmdir. Only empty directories may be removed here.
            if not any(files for _, _, files in os.walk(batch, followlinks=False)):
                for folder, _dirs, _files in os.walk(batch, topdown=False, followlinks=False):
                    with contextlib.suppress(OSError):
                        os.rmdir(folder)
            continue
        data, unclear = _settle_exchanges(batch, data)
        if unclear:
            waiting.append(batch.name)
            continue
        if data.get("state") == "copying":
            # The public file is still intact. Only discard the temporary
            # copy identified by the journal for this batch.
            entries = data["files"]
            if not entries:
                continue
            last = entries[-1]
            target = Path(last["trashed"])
            part = target.with_name(target.name + ".part")
            if identified(last):
                write_manifest(batch, entries)
            elif not publication._present(target) and _regular(last['original']) and publication.digest(Path(last['original'])) == last.get('sha256'):
                part.unlink(missing_ok=True)
                if entries[:-1]:
                    write_manifest(batch,entries[:-1])
                else:
                    discard(batch)
            else:
                waiting.append(batch.name)
            continue
        if data.get("state") == "emptying":
            _erase(batch, data)
            continue
        if data.get("state") != "moving":
            continue
        kept, unclear = [], False
        for entry in data["files"]:
            try:
                if not entry.get("held") or settle_entry(entry):
                    kept.append(entry)
            except (OSError, ValueError):
                kept.append(entry)
                unclear = True
        if unclear:
            write_manifest(batch, kept, state="moving")
            waiting.append(batch.name)
        elif kept:
            write_manifest(batch, kept)
        else:
            discard(batch)
    return waiting


def discard(batch):
    batch = Path(batch)
    (batch / "manifest.json").unlink(missing_ok=True)
    for folder, _dirs, _files in os.walk(batch, topdown=False, followlinks=False):
        with contextlib.suppress(OSError):
            os.rmdir(folder)


def identified(entry):
    trashed = Path(entry["trashed"])
    if not _regular(trashed):
        return False
    if entry.get("sha256"):
        return publication.digest(trashed) == entry["sha256"]
    return bool(entry.get("rewrapped")) or trashed.lstat().st_size == entry.get("size")


def upgrade(batch, data):
    if data.get("version") == VERSION:
        return data
    files = [dict(entry, sha256=publication.digest(Path(entry["trashed"]))) if identified(entry) else entry
             for entry in data["files"]]
    if all(entry.get("sha256") for entry in files):
        write_manifest(batch, files)
        return {"version": VERSION, "files": files}
    return dict(data, files=files)


def _erase(batch, data):
    removed, left = 0, []
    for entry in data["files"]:
        trashed = Path(entry["trashed"])
        try:
            if not publication._present(trashed):
                continue      # already removed by an interrupted emptying, or taken out by hand
            if not entry.get("sha256") or not identified(entry):
                left.append(entry)
                continue
            trashed.unlink()
            removed += 1
        except (OSError, ValueError):
            left.append(entry)
    if left:
        write_manifest(batch, left)
    else:
        discard(batch)
    return removed


def empty_batch(batch):
    data = read_manifest(batch)
    if (data is None or data.get("state") in ("moving", "copying")
            or any(entry.get("exchange") for entry in data["files"])):
        return 0      # a stored text can be the only complete version until the exchange is settled
    data = upgrade(batch, data)
    write_manifest(batch, data["files"], state="emptying")
    return _erase(batch, data)


def protected(batch):
    return read_manifest(batch) is None and any(files for _dir, _dirs, files in os.walk(batch, followlinks=False))
