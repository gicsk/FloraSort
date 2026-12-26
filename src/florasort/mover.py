"""Move one reviewed group's photos into a species subfolder of their own folder, and back
(port of plant-id mover.py; run_dir is now batch_dir and the name resolver is injected).

Shared by the review page (one group at a time) and `florasort-cli apply` (all at once). Every move is
appended to <batch>/moves.csv and the decision records what was moved ("applied" time + "moved"
[from, to] pairs), so a group can be undone on its own. Photos are only ever renamed, never
overwritten. A photo leaves the folder only when the user deletes it on the review page
(delete_photo): it goes to the Windows Recycle Bin, or, on a drive without one, to a subfolder.

A photo can be taken out of its group ("不是这株", aside_photo) and put into another one
(assign_photo); which photos a group has now is worked out by batches.members.

A RAW file with the photo's name, next to it or in a RAW subfolder, goes along ("raw" pairs in the
decision; from RAW\\ to <species folder>\\RAW\\) and comes back with an undo.

New compared with the old tool: one lock per batch folder; a photo must sit inside the batch's
folder to be moved; WinError 32/5 (file in use / access denied, e.g. OneDrive syncing) is retried
after 0.5/1/2/4 s before giving up with PbiError(code=MOVE_FAILED); long paths get the \\\\?\\ prefix.
"""
from __future__ import annotations

import csv
import errno
import logging
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import trash
from .batches import aside_photos, batch_lock, members, origins, read_decisions, write_decisions
from .errors import BadInput, PbiError
from .fsutil import read_json
from .names.parse import parse_genus, parse_name
from .paths import is_cloud_only, long_path

log = logging.getLogger(__name__)

DEFAULT_PATTERN = "{accepted} {cn}"
TIME_FMT = "%Y-%m-%d %H:%M:%S"
MOVE_RETRY_DELAYS = (0.5, 1.0, 2.0, 4.0)
_RETRY_WINERRORS = (32, 5)            # ERROR_SHARING_VIOLATION, ERROR_ACCESS_DENIED
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
KEEP_DIR = "_已删除"                   # deleted photos on a drive without a Recycle Bin
RAW_EXTS = {".rw2", ".orf", ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".arw", ".sr2", ".srf", ".raf", ".dng", ".pef",
            ".srw", ".rwl", ".3fr", ".iiq", ".x3f"}
RAW_DIR = "RAW"
MOVE_KEYS = ("applied", "moved", "in_place", "raw")
NOT_WRITTEN = "审核记录（decisions.json）写不进去：磁盘满了，或文件正被别的程序占用"
# paths of the deleted photos; their fingerprints when they were deleted; photos taken out of the group;
# photos put into it; True once the group has none left
PHOTO_KEYS = ("deleted", "deleted_fp", "exclude", "added", "gone")
SERVER_KEYS = MOVE_KEYS + PHOTO_KEYS   # facts about photos: never taken from the page's autosave
_sleep = time.sleep                   # replaced in tests


# New photos a run is identifying: until it has saved them in a group they can go nowhere else.
_claims: dict[str, set[str]] = {}


def claim(batch_dir, paths) -> None:
    """Replaces the batch's earlier claim; call it with batch_lock held, [] to release."""
    _claims[_norm(str(batch_dir))] = {_norm(p) for p in paths}


def _claimed(batch_dir, path) -> bool:
    return _norm(path) in _claims.get(_norm(str(batch_dir)), ())


class MoveRefused(BadInput, ValueError):
    """The group cannot be moved as asked (no choice yet, bad name, already moved, …)."""


class MoveError(PbiError):
    """A file operation failed (after retries)."""
    code, status = "MOVE_FAILED", 500


# -- names and folders ------------------------------------------------------------------------------
def safe_folder_name(name: str) -> str:
    """Drop <>:"/\\|?* and control characters, trailing dots/spaces and reserved device names."""
    s = " ".join(_BAD_CHARS.sub("", str(name or "")).split()).rstrip(". ").lstrip()
    if s.split(".")[0].upper() in _RESERVED:
        s = "_" + s
    return s[:120].rstrip(". ")


class _Fields(dict):
    def __missing__(self, key):  # unknown placeholders in a user pattern become ""
        return ""


def _accepted(resolver, sci: str) -> dict:
    try:
        acc = resolver.accepted(sci) if resolver else None
    except Exception:
        log.debug("accepted(%s) failed", sci, exc_info=True)
        acc = None
    return acc if isinstance(acc, dict) and acc.get("name") else {"name": sci, "family": "", "genus": sci.split()[0] if sci else ""}


def _keys(resolver, name: str) -> set:
    try:
        return set(resolver.same_species_keys(name)) if resolver else {"n:" + name}
    except Exception:
        return {"n:" + name}


def _named(text: str, resolver) -> dict | None:
    """What a chosen name stands for: a species, or a genus ("Ficus sp."; a bare "Ficus" when WCVP knows it)."""
    parsed = parse_name(text)
    if parsed:
        return parsed
    g = parse_genus(text)
    if g and not g["marked"]:
        try:
            known = bool(resolver.genus_family(g["genus"]))
        except Exception:               # no resolver: only what is marked "sp."
            known = False
        return g if known else None
    return g


def folder_leaf(sci: str, cn: str, resolver, pattern: str = DEFAULT_PATTERN) -> str:
    """Folder name for a species from the filing pattern ({accepted} {cn} {sci} {family} {genus})."""
    acc = _accepted(resolver, sci)
    fields = _Fields(accepted=acc.get("name") or sci, sci=sci, cn=cn or "", family=acc.get("family") or "",
                     genus=acc.get("genus") or "")
    try:
        leaf = (pattern or DEFAULT_PATTERN).format_map(fields)
    except (ValueError, IndexError, AttributeError, KeyError):
        leaf = DEFAULT_PATTERN.format_map(fields)
    return safe_folder_name(leaf) or safe_folder_name(sci) or "_"


def _genus_folder(name: str) -> dict | None:
    """parse_genus for a folder that is there already. "Ficus 粗叶榕" is a species whose epithet was left out:
    without "sp." only "Ficus" and "Ficus 榕属" are the genus."""
    g = parse_genus(name)
    return g if g and (g["marked"] or not g["cn_name"] or g["cn_name"].endswith("属")) else None


def source_species_folder(source_dir, sci, cn, resolver, pattern=DEFAULT_PATTERN) -> tuple[str, bool]:
    """(folder, exists): species subfolder inside the photos' own folder. An existing subfolder of
    the same species (any synonym, e.g. 'Callerya reticulata 网络鸡血藤') is reused; otherwise a new
    one named by the pattern ('<accepted name> <中文名>')."""
    source_dir = os.fspath(source_dir)
    keys = _keys(resolver, sci)
    species = bool(parse_name(sci))
    parse = parse_name if species else _genus_folder            # "Ficus sp." matches no species folder
    # the photos' folder is itself this species' folder ("...\Acacia mangium 马占相思"): they are
    # already filed, so never nest "Acacia mangium 马占相思\Acacia mangium 马占相思"
    own = parse(os.path.basename(os.path.normpath(source_dir)))
    if own and _keys(resolver, own["species"]) & keys:
        return os.path.normpath(source_dir), True
    try:
        with os.scandir(long_path(source_dir)) as it:
            subdirs = sorted(e.name for e in it if e.is_dir())
    except OSError:
        subdirs = []
    if not species:                                             # "Ficus sp. 榕属" before "Ficus"
        subdirs.sort(key=lambda d: not (parse_genus(d) or {}).get("marked"))
    for d in subdirs:
        parsed = parse(d)
        if parsed and _keys(resolver, parsed["species"]) & keys:
            return os.path.normpath(os.path.join(source_dir, d)), True
    return os.path.normpath(os.path.join(source_dir, folder_leaf(sci, cn, resolver, pattern))), False


# -- helpers ----------------------------------------------------------------------------------------
def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _inside(path: str, folder: str) -> bool:
    if not folder:
        return False
    p, f = _norm(path), _norm(folder)
    try:
        return os.path.commonpath([p, f]) == f and p != f
    except ValueError:  # different drives
        return False


def _exists(path: str) -> bool:
    return os.path.exists(long_path(path))


def load_groups(batch_dir) -> dict[str, dict]:
    return {str(g["id"]): g for g in _load_results(batch_dir).get("groups", [])}


def _load_results(batch_dir) -> dict:
    results = read_json(Path(batch_dir) / "results.json")
    if not isinstance(results, dict):
        raise MoveRefused("这个批次还没有识别结果")
    return results


def unique_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    n = 1
    while _exists(path):
        path = f"{base}_{n}{ext}"
        n += 1
    return path


def raw_files(folder: str) -> dict[str, list[tuple[str, str]]]:
    """The RAW files in a photo folder and its RAW subfolder: {name without extension, lower case:
    [(subfolder or "", file name)]}. A photo's RAW files are those with its name."""
    found: dict[str, list[tuple[str, str]]] = {}
    for sub in ("", RAW_DIR):
        try:
            with os.scandir(long_path(os.path.join(folder, sub) if sub else folder)) as it:
                names = sorted(e.name for e in it if e.is_file())
        except OSError:
            continue
        for name in names:
            stem, ext = os.path.splitext(name)
            if ext.lower() in RAW_EXTS:
                found.setdefault(stem.lower(), []).append((sub, name))
    return found


def raw_of(photo: str, raws: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]]:
    name = os.path.basename(photo).lower()      # with .dng among photo_exts a photo is not its own RAW
    return [(sub, f) for sub, f in raws.get(os.path.splitext(name)[0], []) if sub or f.lower() != name]


def _targets(src: str, target: str, raws: list[tuple[str, str]]) -> tuple[str, list[tuple[str, str]]]:
    """(where the photo goes, [(RAW, where it goes)]). Nothing is overwritten and the names stay the
    same as each other: when one of them is taken, all get the same number."""
    stem, ext = os.path.splitext(os.path.basename(src))
    n = 0
    while True:
        name = f"{stem}_{n}" if n else stem
        dst = os.path.join(target, name + ext)
        pairs = [(os.path.join(os.path.dirname(src), sub, f), os.path.join(target, sub, name + os.path.splitext(f)[1]))
                 for sub, f in raws]
        if not any(_exists(p) for p in (dst, *(b for _, b in pairs))):
            return dst, pairs
        n += 1


def _retryable(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    if winerror is not None:
        return winerror in _RETRY_WINERRORS
    return isinstance(exc, PermissionError)


def _rename(src: str, dst: str) -> None:
    """Rename without ever overwriting dst (os.rename refuses an existing target on Windows)."""
    s, d = long_path(src), long_path(dst)
    try:
        os.rename(s, d)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 17 and exc.errno != errno.EXDEV:  # not another drive
            raise
        if os.path.exists(d):
            raise FileExistsError(errno.EEXIST, "目标文件已存在", dst) from exc
        shutil.copy2(s, d)
        os.unlink(s)


def _move(src: str, dst: str) -> None:
    """Move one file, retrying while it is in use; MoveError when it still fails."""
    _retry(lambda: _rename(src, dst), "移动", src, f"{src} -> {dst}")


def _retry(fn, verb: str, src: str, detail: str) -> None:
    for delay in (*MOVE_RETRY_DELAYS, None):
        try:
            fn()
            return
        except OSError as exc:
            if delay is None or not _retryable(exc):
                reason = "文件被占用或没有权限" if _retryable(exc) else (exc.strerror or str(exc))
                raise MoveError(f"无法{verb} {os.path.basename(src)}：{reason}", detail=f"{detail}: {exc}") from exc
            log.info("%s busy (%s), retrying in %.1f s", detail, exc, delay)
            _sleep(delay)


def _remove_empty_dir(folder: str) -> None:
    try:
        if os.path.isdir(long_path(folder)) and not os.listdir(long_path(folder)):
            os.rmdir(long_path(folder))  # the species folder was created for these photos
    except OSError:
        pass


def _make_dir(folder: str, made: list[str]) -> None:
    """Make a folder; `made` gets every folder that was not there before, outermost first."""
    new, f = [], folder
    while not os.path.isdir(long_path(f)) and os.path.dirname(f) != f:
        new.append(f)
        f = os.path.dirname(f)
    made.extend(reversed(new))
    os.makedirs(long_path(folder), exist_ok=True)


def _log(batch_dir, rows: list[dict]) -> None:
    """Append to moves.csv, always after decisions.json was written. While the file is open in Excel
    the rows go to moves-<time>.csv: what was done to the photos is done, so this never fails."""
    if not rows:
        return
    for name in ("moves.csv", f"moves-{datetime.now():%Y%m%d-%H%M%S}.csv"):
        path = Path(batch_dir) / name
        try:
            new_file = not path.exists()
            with open(path, "a", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=["time", "group", "action", "from", "to"])
                if new_file:
                    w.writeheader()
                w.writerows(rows)
            return
        except OSError as exc:
            log.warning("cannot write %s: %s", path, exc)


def _rows(now: str, gid: str, action: str, pairs) -> list[dict]:
    return [{"time": now, "group": gid, "action": action, "from": a, "to": b} for a, b in pairs]


# -- public API -------------------------------------------------------------------------------------
def plan(group, decision, resolver, pattern=DEFAULT_PATTERN) -> list[tuple[str, str]]:
    """[(photo, target folder)] for a decision, or MoveRefused (a ValueError) when it cannot be moved."""
    choice = decision.get("choice") or ""
    if not choice or choice == "skip":
        raise MoveRefused("这一组还没有选定物种")
    parsed = _named(decision.get("sci", "") or "", resolver)
    if not parsed:
        raise MoveRefused(f"“{decision.get('sci', '')}”不是可识别的学名：请写到种（如 Ficus hirta）或属（如 Ficus sp.）")
    folders: dict[str, str] = {}
    out = []
    photos = members(group, decision)
    if group.get("photos") and not photos:
        raise MoveRefused("这一组没有照片了（都已删除或移出）")
    for p in photos:
        path = p["path"]
        src_dir = os.path.dirname(path)
        if src_dir not in folders:
            folders[src_dir], _ = source_species_folder(src_dir, parsed["species"], decision.get("cn", ""),
                                                        resolver, pattern)
        out.append((path, folders[src_dir]))
    return out


def target_name(batch_dir, gid, decision: dict, *, resolver, pattern=DEFAULT_PATTERN) -> dict:
    """{"folder": the name of the folder the group would be moved into (the accepted name, or the folder
    that the species has already), "stay": its photos are in that folder now}."""
    with batch_lock(batch_dir):
        group = load_groups(batch_dir).get(str(gid))
        if group is None:
            raise MoveRefused(f"找不到第 {gid} 组")
        now = read_decisions(batch_dir).get(str(gid)) or {}
    steps = plan(group, {**now, **{k: v for k, v in decision.items() if k not in SERVER_KEYS}}, resolver, pattern)
    return {"folder": os.path.basename(steps[0][1]) if steps else "",
            "stay": bool(steps) and all(_norm(t) == _norm(os.path.dirname(p)) for p, t in steps)}


def _record(batch_dir, decisions: dict, rows: list[dict], done: str, then: str = "") -> None:
    """Write down what was done to the photos (`done` and `then`, for the message): decisions.json,
    then moves.csv, which is written also when decisions.json could not be."""
    try:
        write_decisions(batch_dir, decisions)
    except OSError as exc:
        raise MoveError(f"{done}，但{NOT_WRITTEN}。{then}", detail=str(exc)) from exc
    finally:
        _log(batch_dir, rows)


def _move_photo(src: str, target: str, raws: dict, photos: set[str], made: list, moved: list, raw: list) -> None:
    """Move a photo and its RAW files (raws: raw_files of its folder; not one that is a photo of the batch
    itself). What was done is added to made / moved / raw also when a later step fails."""
    _make_dir(target, made)
    home = os.path.dirname(src)     # x.jpg and x.heic share a RAW: it is gone with the first
    dst, pairs = _targets(src, target, [(sub, f) for sub, f in raw_of(src, raws)
                                        if _exists(os.path.join(home, sub, f))
                                        and _norm(os.path.join(home, sub, f)) not in photos])
    _move(src, dst)
    moved.append([src, dst])
    for a, b in pairs:
        _make_dir(os.path.dirname(b), made)
        _move(a, b)
        raw.append([a, b])


def apply_group(batch_dir, gid, decision=None, *, resolver, pattern=DEFAULT_PATTERN) -> dict:
    """Move one group now. decision: the page's latest choice for it (else decisions.json)."""
    gid = str(gid)
    incoming = {k: v for k, v in (decision or {}).items() if k not in SERVER_KEYS}
    with batch_lock(batch_dir):
        restore_deleted(batch_dir)          # a photo taken back out of the Recycle Bin goes along
        decisions = read_decisions(batch_dir, strict=True)
        d = {**(decisions.get(gid) or {}), **incoming}
        if d.get("applied"):
            raise MoveRefused("这一组已经移动过了")
        results = _load_results(batch_dir)
        group = next((g for g in results.get("groups", []) if str(g.get("id")) == gid), None)
        if group is None:
            raise MoveRefused(f"找不到第 {gid} 组")
        folder = results.get("folder") or ""
        if folder and not os.path.isdir(long_path(folder)):
            raise MoveRefused("照片文件夹现在打不开（移动硬盘没接上，或文件夹改了名）")
        steps = plan(group, d, resolver, pattern)
        # photos already in a folder of the chosen species stay where they are
        in_place = [src for src, target in steps if _norm(target) == _norm(os.path.dirname(src))]
        steps = [(src, target) for src, target in steps if _norm(target) != _norm(os.path.dirname(src))]
        for src, target in steps:
            if not _inside(src, folder):
                raise MoveRefused(f"照片不在批次文件夹内，不能移动：{src}")
            if not _inside(target, folder):
                raise MoveRefused(f"目标文件夹不在批次文件夹内：{target}")
        now = datetime.now().strftime(TIME_FMT)
        moved: list[list[str]] = []
        raw: list[list[str]] = []
        raws = {f: raw_files(f) for f in {os.path.dirname(src) for src, _ in steps}}
        photos = {_norm(p["path"]) for g in results.get("groups", []) for p in g.get("photos") or []}
        made: list[str] = []
        try:
            for src, target in steps:
                if not _exists(src):
                    continue
                _move_photo(src, target, raws[os.path.dirname(src)], photos, made, moved, raw)
        except (MoveError, OSError) as exc:
            raw_left, back = _rollback(raw)
            left, more = _rollback(moved)
            for f in reversed(made):
                _remove_empty_dir(f)
            err = exc if isinstance(exc, MoveError) else MoveError(f"无法移动照片：{exc}", detail=str(exc))
            stuck = len(left) + len(raw_left)
            if stuck:  # keep a record so these can still be undone from the page
                d.update({"applied": now, "moved": left, **({"raw": raw_left} if raw_left else {})})
                decisions[gid] = d
            rows = _rows(now, gid, "move", moved + raw) + _rows(now, gid, "undo", back + more)
            if stuck:
                _record(batch_dir, decisions, rows, f"{err.message}；{stuck} 个文件没能放回原处（去向见批次记录里的 moves.csv）")
                raise MoveError(f"{err.message}；已移动的 {stuck} 个文件没能放回原处，可以稍后“撤销移动”",
                                detail=err.detail) from exc
            _log(batch_dir, rows)
            raise err from exc
        in_place = [p for p in in_place if _exists(p)]
        if not moved and not in_place:
            raise MoveRefused("照片不在原位置（可能已经被移走）")
        d.update({"applied": now, "moved": moved})
        if not parse_name(d["sci"]):
            d["sci"] = _named(d["sci"], resolver)["species"]        # "Ficus" -> "Ficus sp."
        if raw:
            d["raw"] = raw
        else:
            d.pop("raw", None)
        if in_place:
            d["in_place"] = in_place
        else:
            d.pop("in_place", None)
        decisions[gid] = d
        try:
            write_decisions(batch_dir, decisions)
        except OSError as exc:              # without a record the move could never be undone: take it back
            left, back = _rollback(moved + raw)
            for f in reversed(made):
                _remove_empty_dir(f)
            _log(batch_dir, _rows(now, gid, "move", moved + raw) + _rows(now, gid, "undo", back))
            raise MoveError(NOT_WRITTEN + (f"；{len(left)} 个文件没能放回原处，去向见批次记录里的 moves.csv" if left
                                           else "。照片没有移动，请稍后再试"), detail=str(exc)) from exc
        _log(batch_dir, _rows(now, gid, "move", moved + raw) + _rows(now, gid, "in_place", [[p, p] for p in in_place]))
        return d


def _rollback(moved: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    """Put just-moved photos back after a failure: (pairs still moved, pairs restored as [dst, src])."""
    left, back = [], []
    for src, dst in reversed(moved):
        try:
            if _exists(src):
                raise FileExistsError(src)
            _move(dst, src)
            back.append([dst, src])
        except (MoveError, OSError):
            left.insert(0, [src, dst])
    return left, back


def undo_group(batch_dir, gid) -> dict:
    """Move one group's photos back to where they were; the choice itself is kept. RAW files that are
    no longer in the species folder are named in the returned decision's "raw_lost" (not stored)."""
    gid = str(gid)
    with batch_lock(batch_dir):
        decisions = read_decisions(batch_dir, strict=True)
        d = decisions.get(gid) or {}
        if not d.get("applied"):
            raise MoveRefused("这一组还没有移动")
        results = read_json(Path(batch_dir) / "results.json") or {}
        folder = results.get("folder") if isinstance(results, dict) else ""
        if folder and not os.path.isdir(long_path(folder)):
            raise MoveRefused("照片文件夹现在打不开（移动硬盘没接上，或文件夹改了名），没有撤销")
        pairs = d.get("moved") or []
        photo_of = {p["path"]: p for g in (results.get("groups") or [] if isinstance(results, dict) else [])
                    if str(g.get("id")) == gid for p in [*(g.get("photos") or []), *(d.get("added") or [])]}
        done = [*pairs, *(d.get("raw") or [])]
        if pairs and not d.get("in_place") and not any(
                _exists(dst) or (_exists(src) and not _replaced(photo_of.get(src))) for src, dst in pairs):
            raise MoveRefused("物种文件夹里找不到这组照片（文件夹改了名，或照片已移到别处），没有撤销")
        # RAW files taken away by hand do not stop the undo, they are only named
        lost = [os.path.basename(dst) for src, dst in d.get("raw") or [] if not _exists(dst) and not _exists(src)]
        also = f"。另有 {len(lost)} 个 RAW 不在物种文件夹里了（{'、'.join(lost[:3])}{' 等' if len(lost) > 3 else ''}）" if lost else ""
        now, back, failed, outside, taken = datetime.now().strftime(TIME_FMT), [], [], [], []
        for src, dst in reversed(done):
            if folder and not (_inside(src, folder) and _inside(dst, folder)):
                log.warning("undo: skipping %s -> %s outside the batch folder", dst, src)
                outside.append([src, dst])
                continue
            if not _exists(dst):        # no longer in the species folder either: nothing to move back
                continue
            if _exists(src):            # another photo has its name now: it must not take its place
                taken.append([src, dst])
                continue
            try:
                if [src, dst] not in pairs:             # the RAW subfolder may be gone meanwhile
                    os.makedirs(long_path(os.path.dirname(src)), exist_ok=True)
                _move(dst, src)
            except (MoveError, OSError):
                failed.append([src, dst])
                continue
            back.append([dst, src])
            _remove_empty_dir(os.path.dirname(dst))
            if [src, dst] not in pairs and os.path.basename(os.path.dirname(dst)) == RAW_DIR:
                _remove_empty_dir(os.path.dirname(os.path.dirname(dst)))
        if failed or outside or taken:   # keep the record of what is still moved
            still = [p for p in done if p in failed or p in outside or p in taken]
            d["moved"], d["raw"] = [p for p in still if p in pairs], [p for p in still if p not in pairs]
            decisions[gid] = d
            _record(batch_dir, decisions, _rows(now, gid, "undo", back), f"移回了 {len(back)} 个文件")
            if taken:
                names = "、".join(os.path.basename(a) for a, _ in taken[:3]) + (" 等" if len(taken) > 3 else "")
                raise MoveRefused(f"原位置已有同名文件（{names}），{len(taken)} 个文件没有移回；"
                                  "请先把那个文件改名或移走，再点“撤销移动”" + also,
                                  detail="; ".join(f"{b} -> {a}" for a, b in taken))
            if failed:
                raise MoveError(f"有 {len(failed)} 个文件没能移回（文件被占用？），稍后再试“撤销移动”" + also,
                                detail="; ".join(f"{b} -> {a}" for a, b in failed))
            raise MoveRefused(f"有 {len(outside)} 个文件的移动记录不在批次文件夹内，没有自动移回" + also,
                              detail="; ".join(f"{b} -> {a}" for a, b in outside))
        for k in MOVE_KEYS:
            d.pop(k, None)
        decisions[gid] = d
        _record(batch_dir, decisions, _rows(now, gid, "undo", back), "照片已移回", "请稍后再点一次“撤销移动”")
        return {**d, "raw_lost": lost} if lost else d


def _settle(d: dict, group: dict) -> None:
    """"gone": the group has no photo left (deleted or taken out). It leaves the review list."""
    if d.get("applied") or members(group, d) or not (group.get("photos") or d.get("added")):
        d.pop("gone", None)
    else:
        d["gone"] = True


def _set_deleted(d: dict, group: dict, deleted: list[str]) -> None:
    fps = {p: f for p, f in (d.pop("deleted_fp", None) or {}).items() if p in deleted}
    if fps:
        d["deleted_fp"] = fps
    if deleted:
        d["deleted"] = deleted
    else:
        d.pop("deleted", None)
    _settle(d, group)


# -- photos in and out of groups --------------------------------------------------------------------
def _without(items: list, path: str) -> list:
    """Paths, or photo entries, without this photo."""
    return [p for p in items or [] if _norm(p.get("path") if isinstance(p, dict) else p) != _norm(path)]


def _group_of(results: dict, gid: str) -> dict:
    group = next((g for g in results.get("groups", []) if str(g.get("id")) == gid), None)
    if group is None:
        raise MoveRefused(f"找不到第 {gid} 组")
    return group


def aside_photo(batch_dir, gid, path) -> dict:
    """Take a photo out of its group ("不是这株"): it stays where it is and waits among the photos set
    aside until it is put into a group or identified anew. Returns the group's decision."""
    gid = str(gid)
    with batch_lock(batch_dir):
        group = _group_of(_load_results(batch_dir), gid)
        decisions = read_decisions(batch_dir, strict=True)
        d = dict(decisions.get(gid) or {})
        if d.get("applied"):
            raise MoveRefused("这一组已经移动过了，要移出照片请先撤销移动")
        photo = next((p for p in members(group, d) if _norm(p["path"]) == _norm(path)), None)
        if photo is None:
            raise MoveRefused("这一组里没有这张照片（可能已经移出或删除），请重新加载页面")
        _take_out(d, group, photo["path"])
        decisions[gid] = d
        try:
            write_decisions(batch_dir, decisions)
        except OSError as exc:
            raise MoveError(f"{NOT_WRITTEN}。照片没有移出，请稍后再试", detail=str(exc)) from exc
        return d


def _take_out(d: dict, group: dict, path: str) -> None:
    if len(_without(d.get("added"), path)) < len(d.get("added") or []):
        d["added"] = _without(d["added"], path)       # still booked as taken out of its own group
    else:
        d["exclude"] = [*(d.get("exclude") or []), path]
    _settle(d, group)


def assign_photo(batch_dir, gid, path, take=False) -> dict:
    """Put a photo that is set aside into a group, its own one or another. In a group that has been
    moved already it joins the others at once, with its RAW files. take: also a photo that is in
    another group now (merging groups); without it a page that is out of date moves nothing by mistake.
    Returns the group's decision."""
    gid = str(gid)
    with batch_lock(batch_dir):
        results = _load_results(batch_dir)
        group = _group_of(results, gid)
        decisions = read_decisions(batch_dir, strict=True)
        photo = next((p for p in aside_photos(results["groups"], decisions) if _norm(p["path"]) == _norm(path)), None)
        giver = None
        if photo is None and take:
            giver, photo = next(((g, p) for g in results["groups"] if str(g.get("id")) != gid
                                 for p in members(g, decisions.get(str(g.get("id")))) if _norm(p["path"]) == _norm(path)), (None, None))
        if photo is None:
            raise MoveRefused("这张照片已经不在原来的位置（可能已归入别的组或删除），请重新加载页面")
        if _claimed(batch_dir, path):
            raise MoveRefused("正在重新识别这张照片，等识别完成后再操作")
        if giver is not None:
            h = dict(decisions.get(str(giver["id"])) or {})
            if h.get("applied"):
                raise MoveRefused(f"第 {giver['id']} 组已经移动过了，要并入别的组请先撤销移动")
            _take_out(h, giver, photo["path"])
            decisions[str(giver["id"])] = h
        d, src = dict(decisions.get(gid) or {}), photo["path"]
        deleted = {_norm(p) for p in d.get("deleted") or []}
        if any(_norm(p["path"]) == _norm(src) and p.get("fp") == photo.get("fp") for p in group.get("photos") or []) \
                and _norm(src) not in deleted:
            d["exclude"] = _without(d.get("exclude"), src)      # its own photo comes back
        else:
            d["added"] = [*(d.get("added") or []), {k: v for k, v in photo.items() if k != "gid"}]
        made, moved, raw = [], [], []
        now = datetime.now().strftime(TIME_FMT)
        if d.get("applied"):
            target = next((os.path.dirname(p) for p in [*(b for _a, b in d.get("moved") or []), *(d.get("in_place") or [])]), "")
            if not target or not os.path.isdir(long_path(target)):
                raise MoveRefused(f"第 {gid} 组已经移动过，但找不到它的物种文件夹了（改了名或移走了），没有归入")
            if not _inside(target, results.get("folder") or "") and _norm(target) != _norm(results.get("folder") or ""):
                raise MoveRefused(f"目标文件夹不在批次文件夹内：{target}")
            if not _inside(src, results.get("folder") or "") or not _exists(src):
                raise MoveRefused(f"照片不在原位置：{src}")
            if _norm(target) == _norm(os.path.dirname(src)):
                d["in_place"] = [*(d.get("in_place") or []), src]
            else:
                photos = {_norm(p["path"]) for g in results["groups"] for p in g.get("photos") or []}
                try:
                    _move_photo(src, target, raw_files(os.path.dirname(src)), photos, made, moved, raw)
                except (MoveError, OSError) as exc:
                    why, left = getattr(exc, "message", None) or f"无法移动照片：{exc}", _take_back(batch_dir, gid, moved, raw, made)
                    if left:        # keep a record, so that "撤销移动" can finish it
                        d["moved"] = [*(d.get("moved") or []), *(p for p in left if p in moved)]
                        d["raw"] = [*(d.get("raw") or []), *(p for p in left if p in raw)]
                        decisions[gid] = d
                        write_decisions(batch_dir, decisions)
                        why += f"；{len(left)} 个文件没能放回原处，照片算在第 {gid} 组里，可以稍后“撤销移动”"
                    raise MoveError(why, detail=str(exc)) from exc
                d["moved"] = [*(d.get("moved") or []), *moved]
                if raw:
                    d["raw"] = [*(d.get("raw") or []), *raw]
        _settle(d, group)
        decisions[gid] = d
        try:
            write_decisions(batch_dir, decisions)
        except OSError as exc:
            left = _take_back(batch_dir, gid, moved, raw, made)
            raise MoveError(f"{NOT_WRITTEN}。照片没有归入，请稍后再试" + (
                f"；{len(left)} 个文件没能放回原处，去向见批次记录里的 moves.csv" if left else ""), detail=str(exc)) from exc
        _log(batch_dir, _rows(now, gid, "move", moved + raw))
        return d


def _take_back(batch_dir, gid, moved: list, raw: list, made: list) -> list:
    """Undo _move_photo; the pairs that could not be put back."""
    left, back = _rollback(moved + raw)
    for f in reversed(made):
        _remove_empty_dir(f)
    now = datetime.now().strftime(TIME_FMT)
    _log(batch_dir, _rows(now, gid, "move", moved + raw) + _rows(now, gid, "undo", back))
    return left


def _another(photo: dict, fp: str) -> bool:
    """The file at the photo's path (fingerprint fp) is not that photo: its content and the time it was
    taken both differ (a rotated or geotagged one keeps its time)."""
    from .imaging import exif_time
    if not photo.get("fp") or fp == photo["fp"]:
        return False
    taken = exif_time(photo["path"])
    return bool(taken and photo.get("time")
                and taken.strftime(TIME_FMT) != str(photo["time"]).replace("T", " ")[:19])


def _replaced(photo: dict | None) -> bool:
    """Another photo lies at this photo's old place now."""
    from .imaging import fingerprint
    try:
        return bool(photo and _exists(photo["path"]) and not is_cloud_only(photo["path"])
                    and _another(photo, fingerprint(photo["path"])))
    except OSError as exc:
        log.info("cannot read %s: %s", photo["path"], exc)
        return False


def _file_fp(photo: dict) -> str | None:
    """The fingerprint of the file at the photo's path now; MoveRefused when it is another photo."""
    from .imaging import fingerprint
    path = photo["path"]
    try:
        fp = fingerprint(path)
    except OSError:                     # in use: the deletion itself will tell
        return None
    if _another(photo, fp):
        raise MoveRefused(f"{os.path.basename(path)} 现在是另一张照片（文件被换过），没有删除；"
                          "要把列表里的旧照片移除，请先给新文件改名")
    return fp


def delete_photo(batch_dir, gid, path) -> tuple[dict, str]:
    """Delete one photo of an unmoved group, or one that is set aside (gid: the group it comes from):
    (decision, where it is now). It goes to the Recycle Bin ("bin"; an online-only OneDrive photo to the
    one on the web, "cloud"); where Windows would destroy it at once, to a subfolder KEEP_DIR next to it
    ("folder"). A photo that is no longer there ("missing") is only taken off the page. results.json
    stays as it is: a run in progress saves it from memory."""
    gid = str(gid)
    with batch_lock(batch_dir):
        results = _load_results(batch_dir)
        group = _group_of(results, gid)
        decisions = read_decisions(batch_dir, strict=True)
        d = dict(decisions.get(gid) or {})
        same = lambda items: next((p for p in items if _norm(p["path"]) == _norm(path)), None)     # noqa: E731
        photo = same(members(group, d))
        waiting = same(aside_photos(results["groups"], decisions)) if photo is None else None
        if photo is None and waiting is None:
            if _norm(path) in {_norm(p) for p in d.get("deleted") or []}:
                return d, "missing"
            raise MoveRefused("这一组里没有这张照片（可能已经移出），请重新加载页面")
        photo = photo or waiting
        src = photo["path"]
        if not _inside(src, results.get("folder") or ""):
            raise MoveRefused(f"照片不在批次文件夹内，不能删除：{src}")
        if d.get("applied") and waiting is None:
            raise MoveRefused("这一组已经移动过了，要删除照片请先撤销移动")
        if _claimed(batch_dir, src):
            raise MoveRefused("正在重新识别这张照片，等识别完成后再操作")
        where, to, fp = "missing", "", None
        if _exists(src):
            cloud = is_cloud_only(src)      # its content is not on this computer: not read, not in the local bin
            fp = None if cloud else _file_fp(photo)
            if trash.can_recycle(src):
                _retry(lambda: trash.recycle(src), "删除", src, f"recycle {src}")
                where, to = ("cloud", "OneDrive 网页版回收站") if cloud else ("bin", "回收站")
            else:
                keep = os.path.join(os.path.dirname(src), KEEP_DIR)
                try:
                    os.makedirs(long_path(keep), exist_ok=True)
                except OSError as exc:
                    raise MoveError(f"无法删除 {os.path.basename(src)}：{exc.strerror or exc}", detail=str(exc)) from exc
                to = unique_path(os.path.join(keep, os.path.basename(src)))
                _move(src, to)
                where = "folder"
        home = origins(results["groups"]).get(_norm(src), (group, photo))[0]    # booked there, see batches.origins
        hid = str(home["id"])
        h = d if hid == gid else dict(decisions.get(hid) or {})
        if fp:
            h["deleted_fp"] = {**(h.get("deleted_fp") or {}), src: fp}
        _set_deleted(h, home, [*(p for p in h.get("deleted") or [] if isinstance(p, str)), src])
        decisions[hid] = h
        if hid != gid:
            if len(_without(d.get("added"), src)) < len(d.get("added") or []):
                d["added"] = _without(d["added"], src)
            elif waiting is None:       # one of its own that has been in a later group since
                d["exclude"] = [*(d.get("exclude") or []), src]
            _settle(d, group)
        decisions[gid] = d
        _record(batch_dir, decisions, _rows(datetime.now().strftime(TIME_FMT), gid, "delete", [[src, to]]),
                "照片已经删除", "请稍后再点一次删除，把它从列表移除")
        log.info("photo of group %s deleted (%s): %s", gid, where, src)
        return d, where


def restore_deleted(batch_dir) -> bool:
    """Deleted photos that are back at their place (restored from the Recycle Bin) belong to their
    group again; True when anything changed. Another photo that now has the same name does not count,
    nor does one that is listed in a later group. A moved group stays as it is: the next run lists the
    photo as a new one. Also marks groups whose photos were all taken out ("gone")."""
    if not any(isinstance(d, dict) and (d.get("deleted") or d.get("exclude")) for d in read_decisions(batch_dir).values()):
        return False
    from .imaging import fingerprint
    with batch_lock(batch_dir):
        groups, decisions, back, changed = load_groups(batch_dir), read_decisions(batch_dir, strict=True), [], False
        home = {path: str(g["id"]) for path, (g, _p) in origins(groups.values()).items()}
        for gid, d in decisions.items():
            if not isinstance(d, dict) or gid not in groups:
                continue
            if d.get("deleted"):
                fps = {**{p["path"]: p.get("fp") for p in groups[gid].get("photos") or []}, **(d.get("deleted_fp") or {})}
                out = {_norm(p) for p in d.get("exclude") or []}
                here = []
                for p in d["deleted"]:
                    try:
                        if home.get(_norm(p)) == gid and not _claimed(batch_dir, p) and (not d.get("applied") or _norm(p) in out) and _exists(p) \
                                and not is_cloud_only(p) and fps.get(p) in (None, "", fingerprint(p)):
                            here.append(p)
                    except OSError as exc:
                        log.info("cannot read %s: %s", p, exc)
                if here:
                    _set_deleted(d, groups[gid], [p for p in d["deleted"] if p not in here])
                    back += _rows(datetime.now().strftime(TIME_FMT), gid, "restore", [["", p] for p in here])
            was = d.get("gone")
            _settle(d, groups[gid])
            changed = changed or was != d.get("gone")
        if back or changed:
            write_decisions(batch_dir, decisions)
            _log(batch_dir, back)
        return bool(back or changed)


def merge_page_save(batch_dir, page_decisions: dict) -> dict:
    """The page saves its decisions, all of them or (when it is being closed) only those of the groups it takes for
    not moved: a group it does not mention stays as it is. What was moved or deleted and which photos a group has
    is owned by the server, never by the page."""
    if not isinstance(page_decisions, dict):
        raise MoveRefused("保存的内容格式不对")
    with batch_lock(batch_dir):
        current = read_decisions(batch_dir, strict=True)
        out: dict[str, dict] = {}
        for gid, d in page_decisions.items():
            if not isinstance(d, dict):
                continue
            d = {k: v for k, v in d.items() if k not in SERVER_KEYS}
            cur = current.get(str(gid)) or {}
            d.update({k: cur[k] for k in PHOTO_KEYS if k in cur})
            if cur.get("applied"):
                d.update({k: cur[k] for k in (*MOVE_KEYS, "choice", "sci", "cn") if k in cur})
            out[str(gid)] = d
        for gid, d in current.items():
            if gid not in out and isinstance(d, dict):
                out[gid] = d
        write_decisions(batch_dir, out)
        return out


def reused_names(batch_dir) -> list[str]:
    """Old places of moved photos where another photo lies now (a second camera, a counter that started
    again). Such a photo is not identified: two groups with one path could not be told apart after an
    undo. The user is told to give it another name."""
    from .imaging import fingerprint
    groups, out = load_groups(batch_dir), []
    for gid, d in read_decisions(batch_dir).items():
        if not isinstance(d, dict) or not d.get("applied") or gid not in groups:
            continue
        photo_of = {p["path"]: p for p in [*(groups[gid].get("photos") or []), *(d.get("added") or [])]}
        for src, dst in d.get("moved") or []:
            photo = photo_of.get(src)
            try:
                if not photo or not photo.get("fp") or not _exists(src) or is_cloud_only(src):
                    continue
                # while the moved photo is still there, any other content is another photo; when the
                # species folder was filed away, this may be the photo itself, put back and edited
                if fingerprint(src) != photo["fp"] if _exists(dst) else _replaced(photo):
                    out.append(src)
            except OSError as exc:
                log.info("cannot read %s: %s", src, exc)
    return out


def current_path(batch_dir, path, gid=None) -> str:
    """Where a photo of this batch is now (it may have been moved by a confirmed group). gid: the group
    it belongs to; another photo may lie at its old place."""
    target = _norm(path)
    decisions = None
    if gid is not None:
        decisions = read_decisions(batch_dir)
        d = decisions.get(str(gid))
        for pair in (d.get("moved") or [] if isinstance(d, dict) else []):
            if len(pair) == 2 and _norm(pair[0]) == target:
                photo = next((p for p in [*((load_groups(batch_dir).get(str(gid)) or {}).get("photos") or []),
                                          *(d.get("added") or [])] if p["path"] == path), None)
                if _exists(pair[1]) or _replaced(photo):
                    return pair[1]
    if _exists(path):
        return path
    for d in (read_decisions(batch_dir) if decisions is None else decisions).values():
        if not isinstance(d, dict):
            continue
        for pair in d.get("moved", []) or []:
            if len(pair) == 2 and (pair[0] == path or _norm(pair[0]) == target):
                return pair[1]
    return path
