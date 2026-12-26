"""Batches on another computer or drive (SPEC 5.5).

A batch record can be written into one small file next to its photos ("批次记录_<time>.zip"): the
results, the review decisions, the thumbnails and the Pl@ntNet / Baidu / Bot.CLIP answers, but no photos.
Where the photo folder is connected or copied to another computer, the file makes the batch there
again. The same change of paths serves a batch whose folder got another drive letter or name.

In the file every path starts with ROOT instead of the photo folder. A file can come from somebody
else: only the parts listed here are read, with size limits, and no path in it may lead out of the
photo folder.

A record that is replaced or changed here is never lost: what a crash interrupted is put right at the
next start (recover).
"""
from __future__ import annotations

import contextlib
import csv
import ctypes
import io
import json
import logging
import os
import re
import shutil
import time
import uuid
import zipfile
import zlib
from datetime import datetime
from pathlib import Path

from . import __version__, mover
from .batches import TMP_PREFIX, batch_lock, known_photos, norm_folder, read_decisions, summarize
from .errors import BadInput, Conflict, NotFound, PbiError
from .fsutil import now_iso, read_json, write_json
from .paths import is_cloud_only, long_path
from .sources import plantnet

log = logging.getLogger(__name__)

FORMAT, VERSION = "plantbatchid-batch", 1      # the program's first name: both older and newer versions read it
ROOT = "{folder}"                       # stands for the photo folder
FILE_PREFIX = "批次记录_"
MAX_JSON, MAX_THUMB, MAX_THUMBS, MAX_TOTAL = 300_000_000, 5_000_000, 200_000, 4_000_000_000
SAMPLE = 8                              # photos whose content is compared with the record
_THUMB = re.compile(r"^thumbs/[0-9a-f]{16}\.jpg$")
_FP = re.compile(r"^[0-9a-f]{8,40}$")
_MOVES = re.compile(r"moves(-\d{8}-\d{6})?\.csv")
UNREADABLE = (OSError, ValueError, RuntimeError, EOFError, TypeError, AttributeError, KeyError, zipfile.BadZipFile, zlib.error, csv.Error)
RECORD_ID = "record_id"                 # which import made this record: a page opened before must not write into it
JOURNAL = "relocating.json"             # the decisions as they were before the photo folder changed
DRIVE_REMOTE = 4
PER_PHOTO = ("botclip", "baidu")        # answers kept per photo: the namespaces in cache.sqlite, a list each
WAITS = (0.2, 0.5, 1.0, None)           # a file may be being read by another program


# -- paths ------------------------------------------------------------------------------------------
def swap(obj, old: str, new: str):
    """obj with every string (also dict keys) that is `old` or a path under it led to `new` instead."""
    old, new = old.rstrip("\\/"), new.rstrip("\\/")
    low, n = os.path.normcase(old), len(old)

    def one(s: str) -> str:
        return new + s[n:] if s[n:n + 1] in ("", "\\", "/") and os.path.normcase(s[:n]) == low else s

    def walk(o):
        if isinstance(o, str):
            return one(o)
        if isinstance(o, dict):
            return {(one(k) if isinstance(k, str) else k): walk(v) for k, v in o.items()}
        return [walk(v) for v in o] if isinstance(o, list) else o
    return walk(obj)


def _moves(batch_dir: Path) -> list[Path]:
    return sorted(Path(batch_dir).glob("moves*.csv"))


def _swap_csv(text: str, old: str, new: str) -> str:
    out = io.StringIO(newline="")
    csv.writer(out).writerows(swap(list(csv.reader(io.StringIO(text, newline=""))), old, new))
    return out.getvalue()


def _text(path: Path) -> str:
    """A CSV file; a spreadsheet program may have saved it in the Chinese code page."""
    data = path.read_bytes()
    for enc in ("utf-8-sig", "gbk"):
        with contextlib.suppress(UnicodeDecodeError):
            return data.decode(enc)
    return data.decode("utf-8", "replace")


def _changed(batch_dir: Path) -> str:
    """When the record last changed: a run or a decision. (An import or a new photo folder is no change:
    they keep the times of the files, see _keep_times.)"""
    times = [os.path.getmtime(p) for p in (Path(batch_dir) / "results.json", Path(batch_dir) / "decisions.json") if p.is_file()]
    return datetime.fromtimestamp(max(times)).isoformat(timespec="seconds") if times else ""


def _keep_times(times: dict[Path, float]) -> None:
    for path, t in times.items():
        with contextlib.suppress(OSError):
            os.utime(path, (t, t))


def _retry(action) -> None:
    for wait in WAITS:
        try:
            action()
            return
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def _record_state(batch_dir: Path) -> str:
    """"" = nothing to lose here, "batch" = a record with groups; PbiError when that cannot be told."""
    path, got = Path(batch_dir) / "results.json", []
    if not path.exists():
        return ""
    try:
        _retry(lambda: got.append(path.read_bytes()))
        return "batch" if json.loads(got[0].decode("utf-8-sig")).get("groups") else ""
    except (OSError, ValueError, AttributeError) as exc:
        raise PbiError("这台电脑上这个批次的记录现在读不出来，没有导入。请稍后再试；如果一直这样，请先在批次页删除这条记录",
                       code="RECORD_UNREADABLE", detail=str(exc)) from exc


def folder_missing(folder: str) -> bool:
    """The photo folder is not there now (an external drive is unplugged or has another letter). Network
    drives are not asked: when they are offline that can take many seconds."""
    drive = os.path.splitdrive(folder or "")[0]
    if not folder or not drive or drive.startswith(("\\\\", "//")):
        return False
    try:
        if ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == DRIVE_REMOTE:
            return False
    except (AttributeError, OSError):
        pass
    return not os.path.isdir(long_path(folder))


# -- export -----------------------------------------------------------------------------------------
def _ungrouped(results: dict) -> list[str]:
    """Photos of an unfinished batch that are in no group yet."""
    fps = results.get("ungrouped")
    return [f for f in fps if isinstance(f, str) and f] if isinstance(fps, list) else []


def _answers(kv, results: dict) -> dict:
    """The answers that cost quota, so that recomputing on the other computer costs none."""
    project, pn = (results.get("settings") or {}).get("project") or "", []
    photos = [p.get("fp") for g in results.get("groups") or [] for p in g.get("photos") or [] if p.get("fp")] + _ungrouped(results)
    for g in results.get("groups") or []:
        fps = [f for f in g.get("plantnet_fps") or [] if f]
        if not fps:
            continue
        of = {plantnet.cache_key(fps, g.get("plantnet_project") or project, nb, lang, True): (nb, lang)
              for nb in range(1, 21) for lang in ("zh", "en")}
        pn += [{"fps": fps, "project": g.get("plantnet_project") or project, "nb": of[k][0], "lang": of[k][1], "value": v}
               for k, v in kv.get_many(plantnet.NS, list(of)).items()]
    return {"plantnet": pn, **{ns: got for ns in PER_PHOTO if (got := kv.get_many(ns, photos))}}


def export_batch(store, kv, batch_id: str, dest) -> Path:
    """Write the record into the folder `dest`; returns the file."""
    d = store._existing(batch_id)
    with batch_lock(d):
        results = read_json(d / "results.json")
        if not isinstance(results, dict) or not results.get("groups"):
            raise BadInput("这个批次还没有识别结果，没有可以导出的内容")
        decisions, changed = read_decisions(d, strict=True), _changed(d)
        moves = {p.name: _text(p) for p in _moves(d) if _MOVES.fullmatch(p.name)}
        position = read_json(d / "review_pos.json")
    folder, info = results.get("folder") or "", summarize(batch_id, results, decisions)
    manifest = {"format": FORMAT, "version": VERSION, "app_version": __version__, "exported": now_iso(), "changed": changed,
                "name": info["name"], "folder": folder, "groups": info["groups"], "photos": info["photos"], "moved": info["moved"]}
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    here = bool(folder) and norm_folder(dest) == norm_folder(folder)
    path = dest / (f"{FILE_PREFIX}{datetime.now():%Y%m%d-%H%M%S}.zip" if here else f"{batch_id}-{FILE_PREFIX}{datetime.now():%Y%m%d-%H%M%S}.zip")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            def put(name, obj):
                zf.writestr(name, json.dumps(obj, ensure_ascii=False))
            put("manifest.json", manifest)
            put("results.json", {**swap(results, folder, ROOT), "folder": ROOT})
            put("decisions.json", swap(decisions, folder, ROOT))
            put("answers.json", _answers(kv, results))
            if isinstance(position, dict):
                put("review_pos.json", position)
            for name, text in moves.items():
                zf.writestr(name, _swap_csv(text, folder, ROOT))
            for p in sorted((d / "thumbs").glob("*.jpg")):
                if _THUMB.match("thumbs/" + p.name):
                    zf.write(p, "thumbs/" + p.name, zipfile.ZIP_STORED)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    log.info("batch %s exported to %s", batch_id, path)
    return path


# -- import -----------------------------------------------------------------------------------------
def _read(zf: zipfile.ZipFile, name: str, limit: int) -> bytes | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > limit:
        raise BadInput("批次记录文件里的内容过大，没有导入", detail=name)
    with zf.open(info) as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise BadInput("批次记录文件里的内容过大，没有导入", detail=name)
    return data


def _json(zf: zipfile.ZipFile, name: str, limit: int = MAX_JSON):
    data = _read(zf, name, limit)
    return None if data is None else json.loads(data.decode("utf-8"))


def _manifest(zf: zipfile.ZipFile) -> dict:
    m = _json(zf, "manifest.json", 100_000)
    if not isinstance(m, dict) or m.get("format") != FORMAT:
        raise BadInput("这不是 FloraSort 的批次记录文件")
    if not isinstance(m.get("version"), int) or m["version"] > VERSION:
        raise BadInput("这个批次记录来自更新的版本，请先更新 FloraSort")
    return m


def _records(folder) -> tuple[list[dict], list[tuple[str, str]]]:
    """(the batch record files of a photo folder, the newest first; [(file, why)] of those that cannot be read)."""
    found, bad = [], []
    try:
        names = [n for n in os.listdir(long_path(str(folder))) if FILE_PREFIX in n and n.lower().endswith(".zip")]
    except (OSError, ValueError):
        return [], []
    for n in names:
        path = os.path.join(str(folder), n)
        try:
            if is_cloud_only(path):
                bad.append((n, "cloud"))
                continue
            with zipfile.ZipFile(long_path(path)) as zf:
                m = _manifest(zf)
        except (*UNREADABLE, PbiError) as exc:
            log.info("not a batch record: %s (%s)", path, exc)
            bad.append((n, "broken"))
            continue
        found.append({"file": n, **{k: str(m.get(k) or "") for k in ("name", "exported", "changed")},
                      **{k: m[k] if isinstance(m.get(k), int) else 0 for k in ("groups", "photos", "moved")}})
    return sorted(found, key=lambda r: r["exported"], reverse=True), bad


def find_record(folder) -> dict | None:
    """The newest batch record file in a photo folder: {"file", "name", "groups", "photos", "moved",
    "exported", "changed"}, or None."""
    return next(iter(_records(folder)[0]), None)


def _stamp(name: str) -> str:
    """The time in the name of a record file."""
    m = re.search(r"\d{8}-\d{6}", name[name.find(FILE_PREFIX):])
    return m.group(0) if m else ""


def _safe(obj) -> None:
    """No path may lead out of the photo folder."""
    if isinstance(obj, str):
        if obj.startswith(ROOT) and ".." in re.split(r"[\\/]", obj):
            raise BadInput("批次记录里有不合规的路径，没有导入", detail=obj[:200])
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _safe(k)
            _safe(v)
    elif isinstance(obj, list):
        for v in obj:
            _safe(v)


def _path_ok(path) -> bool:
    """A file in the photo folder or below it."""
    return isinstance(path, str) and path[:len(ROOT) + 1] in (ROOT + "\\", ROOT + "/") and len(path) > len(ROOT) + 1 \
        and ":" not in path[len(ROOT):] and "\0" not in path


def _typed(d: dict, kinds: dict) -> bool:
    """Every value that is there has its type."""
    return all(d.get(k) is None or isinstance(d[k], t) for t, keys in kinds.items() for k in keys)


def _photo_ok(p) -> bool:
    return isinstance(p, dict) and _path_ok(p.get("path")) and _typed(p, {str: ("fp", "time", "thumb"), list: ("gps",)}) \
        and (not p.get("gps") or (len(p["gps"]) == 2 and all(isinstance(x, (int, float)) for x in p["gps"])))


def _candidate_ok(c) -> bool:
    return isinstance(c, dict) and isinstance(c.get("sci"), str) \
        and _typed(c, {str: ("cn", "cn_source", "target", "family", "family_cn", "accepted"), dict: ("evidence",), list: ("related", "aliases"),
                       (int, float): ("share",)}) \
        and all(isinstance(e, dict) and _typed(e, {(int, float): ("p", "rank")}) for e in (c.get("evidence") or {}).values())


def _decision_ok(d) -> bool:
    """What is known about the photos of a group is a list of files in the photo folder."""
    return isinstance(d, dict) and _typed(d, {str: ("choice", "target", "sci", "cn", "applied"), dict: ("deleted_fp",),
                                              list: ("exclude", "deleted", "in_place", "moved", "raw", "added")}) \
        and all(_path_ok(p) for k in ("exclude", "deleted", "in_place") for p in d.get(k) or []) \
        and all(isinstance(p, list) and len(p) == 2 and _path_ok(p[0]) and _path_ok(p[1]) for k in ("moved", "raw") for p in d.get(k) or []) \
        and all(isinstance(f, str) for f in (d.get("deleted_fp") or {}).values()) and all(_photo_ok(p) for p in d.get("added") or [])


def _baidu_ok(b: dict) -> bool:
    return _typed(b, {list: ("fps", "no_latin"), dict: ("names",)}) and all(isinstance(f, str) for f in b.get("fps") or []) \
        and all(isinstance(x, str) for kv in (b.get("names") or {}).items() for x in kv) \
        and all(isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) and isinstance(x[1], (int, float)) for x in b.get("no_latin") or [])


def _group_ok(g) -> bool:
    return isinstance(g, dict) and type(g.get("id")) is int and g["id"] > 0 \
        and isinstance(g.get("photos"), list) and bool(g["photos"]) and all(_photo_ok(p) for p in g["photos"]) \
        and _typed(g, {list: ("candidates", "used", "plantnet_fps"), dict: ("status", "errors", "sources", "llm", "baidu"), str: ("confidence", "plantnet_project")}) \
        and all(isinstance(f, str) for k in ("used", "plantnet_fps") for f in g.get(k) or []) \
        and _baidu_ok(g.get("baidu") or {}) \
        and all(_candidate_ok(c) for c in g.get("candidates") or [])


def _check_record(results, decisions) -> None:
    """The parts the app relies on have the right shape; what the page would load stays local."""
    bad = BadInput("批次记录文件的内容不完整，没有导入")
    if not isinstance(results, dict) or not isinstance(results.get("groups"), list) or not isinstance(decisions, dict) \
            or not _typed(results, {dict: ("settings",), str: ("created", "updated"), list: ("refresh_left", "sources")}):
        raise bad
    ids = [g["id"] for g in results["groups"] if _group_ok(g)]
    if not ids or len(ids) != len(results["groups"]) or len(set(ids)) != len(ids) or not all(_decision_ok(d) for d in decisions.values()):
        raise bad
    added = [p for d in decisions.values() for p in d.get("added") or []]
    for g in results["groups"]:
        for c in g.get("candidates") or []:
            c.pop("archive_target", None)           # the library of the other computer
            if c.get("gallery_ref") and not _THUMB.match(str(c["gallery_ref"])):
                c["gallery_ref"] = ""
            c["related"] = [u for u in c.get("related") or [] if isinstance(u, str) and u.startswith("https://")]
    for p in [*(p for g in results["groups"] for p in g["photos"]), *added]:
        if not _THUMB.match(str(p.get("thumb") or "")):
            p["thumb"] = ""
    _safe(results)
    _safe(decisions)


def _unmoved_copy(results: dict, decisions: dict) -> int:
    """These photos were copied before the groups were moved: the groups are chosen, but not moved, here.
    (Not so when other photos have these names now, e.g. of a camera whose counter started again.)"""
    n = 0
    groups = {str(g["id"]): g for g in results["groups"]}
    for gid, d in decisions.items():
        pairs = d.get("moved") or []
        photo_of = {p["path"]: p for p in [*(groups.get(gid) or {}).get("photos", []), *(d.get("added") or [])]}
        if d.get("applied") and pairs and all(os.path.exists(long_path(a)) and not os.path.exists(long_path(b))
                                              and not mover._replaced(photo_of.get(a)) for a, b in pairs):
            for k in mover.MOVE_KEYS:
                d.pop(k, None)
            n += 1
    return n


def _same_photo(photo: dict, path: str) -> bool:
    """The file is this photo; GPS or keywords may have been written into it since (the time it was taken stays)."""
    from .imaging import exif_time, fingerprint
    if fingerprint(path) == photo["fp"]:
        return True
    taken = exif_time(path)
    return bool(taken and photo.get("time") and taken.strftime(mover.TIME_FMT) == str(photo["time"]).replace("T", " ")[:19])


def _compare(results: dict, decisions: dict) -> int:
    """How many photos are not where the record says; BadInput when these are not its photos."""
    now = {mover._norm(a): b for d in decisions.values() if isinstance(d, dict) and d.get("applied")
           for a, b in (p for p in d.get("moved") or [] if isinstance(p, list) and len(p) == 2)}
    photos = [(p, now.get(mover._norm(p["path"]), p["path"])) for p in known_photos(results["groups"], decisions)]
    there = [(p, path) for p, path in photos if os.path.exists(long_path(path))]
    if photos and not there:
        raise BadInput("这个文件夹里没有这个批次的照片，请选照片所在的文件夹", code="NO_PHOTOS")
    step, same, other = max(1, len(there) // SAMPLE), 0, 0
    for p, path in there[::step][:SAMPLE]:
        try:
            if p.get("fp") and not is_cloud_only(path):
                ok = _same_photo(p, path)
                same, other = same + ok, other + (not ok)
        except OSError as exc:
            log.info("cannot read %s: %s", path, exc)
    if other > same:
        raise BadInput("这个文件夹里的照片不是这个批次的（文件名相同，内容不同）", code="OTHER_PHOTOS")
    return len(photos) - len(there)


def _keep_answers(kv, answers, results: dict) -> None:
    """Only answers about photos of this batch, and none that is known here already."""
    if not isinstance(answers, dict):
        return
    own = {*(p.get("fp") for g in results["groups"] for p in g["photos"]), *_ungrouped(results)}
    got = {}
    for a in answers.get("plantnet") or []:
        try:
            if isinstance(a["value"], dict) and a["fps"] and set(a["fps"]) <= own:
                got[plantnet.cache_key(a["fps"], str(a["project"]), int(a["nb"]), str(a["lang"]), True)] = a["value"]
        except (KeyError, TypeError, ValueError):
            continue
    of = {ns: answers[ns] if isinstance(answers.get(ns), dict) else {} for ns in PER_PHOTO}
    for ns, items in ((plantnet.NS, got), *((ns, {k: v for k, v in items.items() if k in own and isinstance(v, list) and _FP.match(k)})
                                            for ns, items in of.items())):
        have = kv.get_many(ns, list(items))
        kv.put_many(ns, {k: v for k, v in items.items() if k not in have})


def _swap_dirs(new: Path, final: Path) -> None:
    """Put the unpacked record in its place; an earlier one is only gone once the new one is there."""
    old = final.with_name(f"{TMP_PREFIX}old-{final.name}")
    if old.exists() and final.exists():
        shutil.rmtree(old, ignore_errors=True)
    try:
        if final.exists():
            _retry(lambda: os.rename(final, old))
    except OSError as exc:
        raise PbiError("原来的批次记录正被占用，没有导入，请关闭它的审核页后再试", detail=str(exc)) from exc
    try:
        _retry(lambda: os.rename(new, final))
    except OSError as exc:
        if old.exists():
            _retry(lambda: os.rename(old, final))
        raise PbiError("批次记录写不进去，没有导入，请稍后再试", detail=str(exc)) from exc
    shutil.rmtree(old, ignore_errors=True)


def _unpack(path: str, tmp: Path, folder: str) -> tuple[dict, dict, dict, object]:
    """(manifest, results, decisions, answers) of a record file, with paths in `folder`; the thumbnails,
    the history of moves and the place on the review page go into tmp."""
    with zipfile.ZipFile(long_path(path)) as zf:
        manifest = _manifest(zf)
        results, decisions = _json(zf, "results.json"), _json(zf, "decisions.json") or {}
        _check_record(results, decisions)
        answers, position = _json(zf, "answers.json"), _json(zf, "review_pos.json", 100_000)
        names = set(zf.namelist())
        thumbs, moves = [n for n in names if _THUMB.match(n)], [n for n in names if _MOVES.fullmatch(n)]
        if len(thumbs) > MAX_THUMBS or len(moves) > 1000 or sum(zf.getinfo(n).file_size for n in thumbs + moves) > MAX_TOTAL:
            raise BadInput("批次记录文件里的内容过大，没有导入")
        (tmp / "thumbs").mkdir()
        for n in thumbs:
            (tmp / n).write_bytes(_read(zf, n, MAX_THUMB))
        for n in moves:
            (tmp / n).write_text(_swap_csv(_read(zf, n, MAX_JSON).decode("utf-8-sig"), ROOT, folder), encoding="utf-8-sig", newline="")
    if isinstance(position, dict) and position.get("gid"):
        write_json(tmp / "review_pos.json", {k: str(position.get(k) or "")[:40] for k in ("gid", "filter", "time")})
    return manifest, {**swap(results, ROOT, folder), "folder": folder}, swap(decisions, ROOT, folder), answers


def import_batch(store, kv, folder, file: str | None = None, *, replace: bool = False, backup_dir=None, quiet=None) -> dict:
    """Make the batch recorded in a file of the photo folder: {"batch_id", "groups", "photos", "missing",
    "unmoved", "skipped": newer record files that cannot be read}. A record this computer has for the folder is only replaced with replace=True, after it
    was exported to backup_dir. quiet(batch id): a context in which no run of that batch starts or goes on."""
    folder = os.path.normpath(os.path.abspath(str(folder)))
    if not os.path.isdir(long_path(folder)):
        raise BadInput(f"文件夹不存在：{folder}")
    skipped: list[str] = []
    if file is None:
        found, bad = _records(folder)
        if not found and bad:
            name, why = max(bad, key=lambda x: _stamp(x[0]))
            raise BadInput(f"批次记录文件“{name}”只在云端，请先在资源管理器里右键选“始终保留在此设备上”，下载后再导入" if why == "cloud"
                           else f"批次记录文件“{name}”读不出来，可能没有复制完整，请重新复制一次", code="RECORD_UNREADABLE")
        if not found:
            raise NotFound(f"这个文件夹里没有批次记录文件（{FILE_PREFIX}….zip）。请先在原来的电脑上点“导出 → 批次记录”，再把导出的文件放进照片文件夹",
                           code="NO_RECORD")
        file = found[0]["file"]
        skipped = [n for n, _why in bad if _stamp(n) > _stamp(file)]       # newer ones: the user should know
    if os.path.basename(file) != file:
        raise BadInput("批次记录文件要放在照片文件夹里")

    def place() -> tuple[str, Path, str]:
        """(batch id, its folder, what is there); a record is only replaced when that was wanted."""
        bid = store.find_by_folder(folder) or store.new_id(folder)
        there = _record_state(store.dir(bid))
        if there and not replace:
            raise Conflict("这台电脑上已经有这个文件夹的批次", code="BATCH_EXISTS", detail=bid)
        return bid, store.dir(bid), there
    place()
    tmp = Path(store.root) / f"{TMP_PREFIX}new-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()                                     # not mkdtemp: its folders are closed to other users
    try:
        try:
            manifest, results, decisions, answers = _unpack(os.path.join(folder, file), tmp, folder)
            unmoved = _unmoved_copy(results, decisions)
            missing = _compare(results, decisions)
            info = summarize("", results, decisions)
        except UNREADABLE as exc:
            if isinstance(exc, PbiError):
                raise
            raise BadInput("批次记录文件读不出来（可能没有传完整），没有导入", detail=str(exc)) from exc
        (tmp / RECORD_ID).write_text(uuid.uuid4().hex, encoding="ascii")
        write_json(tmp / "decisions.json", decisions)
        bid = place()[0]
        with quiet(bid) if quiet else contextlib.nullcontext():
            bid, final, there = place()             # a run may have made this batch meanwhile
            with batch_lock(final):
                results["batch_id"] = bid
                write_json(tmp / "results.json", results)
                write_json(tmp / "batch.json", {**info, "batch_id": bid})
                with contextlib.suppress(ValueError, OSError):
                    t = datetime.fromisoformat(str(manifest.get("changed") or "")).timestamp()
                    _keep_times({tmp / "results.json": t, tmp / "decisions.json": t})
                if there and backup_dir:
                    export_batch(store, kv, bid, backup_dir)
                _swap_dirs(tmp, final)
        try:
            _keep_answers(kv, answers, results)
        except Exception:                           # they only save quota
            log.exception("cannot keep the answers of the imported batch")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log.info("batch %s imported from %s (%d photos missing, %d groups not moved here)", bid, file, missing, unmoved)
    return {"batch_id": bid, "groups": info["groups"], "photos": info["photos"], "missing": missing, "unmoved": unmoved,
            "skipped": skipped}


def record_id(batch_dir) -> str:
    """Which import made this record ("" = it was made here)."""
    try:
        return (Path(batch_dir) / RECORD_ID).read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return ""


def recover(store) -> None:
    """At the start of the program: put right what a crash interrupted (an import between its two
    renames, a new photo folder between its two files)."""
    for p in sorted(Path(store.root).glob(TMP_PREFIX + "*")):
        rest = p.name[len(TMP_PREFIX):]
        final = p.with_name(rest[4:]) if rest.startswith("old-") else None
        if final is not None and rest[4:] and not final.exists():
            os.rename(p, final)
            log.warning("batch record %s put back after an interrupted import", final.name)
        elif final is not None or rest.startswith("new-"):
            shutil.rmtree(p, ignore_errors=True)
    for j in sorted(Path(store.root).glob("*/" + JOURNAL)):
        _finish(j.parent)


def _finish(d: Path) -> None:
    """A change of the photo folder was interrupted: when results.json still has the old one, the
    decisions go back to it too."""
    was, results = read_json(d / JOURNAL), read_json(d / "results.json")
    if not isinstance(was, dict) or not isinstance(was.get("decisions"), dict) or not isinstance(results, dict):
        return
    if results.get("folder") == was.get("folder"):
        write_json(d / "decisions.json", was["decisions"])
        log.warning("batch %s: an interrupted change of the photo folder was taken back", d.name)
    write_json(d / "batch.json", summarize(d.name, results, read_decisions(d)))
    (d / JOURNAL).unlink(missing_ok=True)


# -- the photo folder is somewhere else now -------------------------------------------------------------
def relocate(store, batch_id: str, folder, *, quiet=None) -> dict:
    """The photo folder has another drive letter, name or place: the record follows it. quiet: see
    import_batch."""
    folder = os.path.normpath(os.path.abspath(str(folder)))
    if not os.path.isdir(long_path(folder)):
        raise BadInput(f"文件夹不存在：{folder}")
    other = store.find_by_folder(folder)
    if other and other != batch_id:
        raise Conflict("这个文件夹已经有另一个批次", code="BATCH_EXISTS", detail=other)
    d = store._existing(batch_id)
    with quiet(batch_id) if quiet else contextlib.nullcontext(), batch_lock(d):
        _finish(d)
        results, decisions = read_json(d / "results.json"), read_decisions(d, strict=True)
        if not isinstance(results, dict) or not results.get("folder"):
            raise BadInput("这个批次没有记录照片文件夹")
        old = results["folder"]
        new_results, new_decisions = {**swap(results, old, folder), "folder": folder}, swap(decisions, old, folder)
        missing = _compare(new_results, new_decisions) if results.get("groups") else 0
        files = [d / "results.json", d / "decisions.json"]
        last = max(p.stat().st_mtime for p in files if p.is_file())
        times = {p: p.stat().st_mtime if p.is_file() else last for p in files}
        try:
            write_json(d / JOURNAL, {"folder": old, "decisions": decisions})
            write_json(d / "decisions.json", new_decisions)
            write_json(d / "results.json", new_results)
        except OSError as exc:
            write_json(d / "decisions.json", decisions)
            (d / JOURNAL).unlink(missing_ok=True)
            _keep_times(times)
            raise PbiError("批次记录写不进去，没有改动", detail=str(exc)) from exc
        _keep_times(times)
        try:                                        # the counts of the list and the history: the change itself is done
            write_json(d / "batch.json", summarize(batch_id, new_results, new_decisions))
            for p in _moves(d):
                p.write_text(_swap_csv(_text(p), old, folder), encoding="utf-8-sig", newline="")
        except (OSError, csv.Error) as exc:
            log.warning("cannot rewrite batch.json or moves.csv of %s: %s", batch_id, exc)
        with contextlib.suppress(OSError):
            (d / JOURNAL).unlink()
    log.info("batch %s: photo folder %s -> %s", batch_id, old, folder)
    return {"batch_id": batch_id, "folder": folder, "missing": missing}


def moved_folder(store, folder) -> dict | None:
    """A batch whose own folder is not there now but has the same name as this one, with these photos:
    {"batch_id", "folder"}. The drive got another letter, or the folder was moved."""
    leaf = os.path.normcase(os.path.basename(os.path.normpath(str(folder))))
    for s in store.list():
        old = s.get("folder") or ""
        if not leaf or os.path.normcase(os.path.basename(os.path.normpath(old))) != leaf or s.get("draft") or not folder_missing(old):
            continue
        d = store.dir(s["batch_id"])
        results = read_json(d / "results.json", {}) or {}
        try:
            decisions = read_decisions(d)
            if known_photos(results.get("groups") or [], decisions):
                _compare(swap(results, old, str(folder)), swap(decisions, old, str(folder)))
                return {"batch_id": s["batch_id"], "folder": old}
        except PbiError:
            continue
    return None
