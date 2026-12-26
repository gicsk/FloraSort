"""Batch records on disk (SPEC 4.12 / 5.3): one folder of photos = one batch.

<data>\\batches\\<batch_id>\\ holds batch.json (summary for the list), results.json (schema 2, a
superset of the old plant-id format), decisions.json (identical to the old mover format),
moves.csv and thumbs\\. Only batch records live here; photos are never touched by this module.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from . import __version__
from .errors import NotFound, PbiError
from .fsutil import now_iso, read_json, slug, write_json
from .names.zh import tidy_results

log = logging.getLogger(__name__)

BATCH_ID_RE = r"^[\w\-.()一-鿿]{1,60}$"
_BATCH_ID = re.compile(BATCH_ID_RE)
CONF_LEVELS = ("高", "中", "低")
PENDING_SOURCES = ("plantnet", "baidu", "botclip", "llm")
FINISHED = ("moved", "deleted")       # decision states of groups that wait for nothing any more

TMP_PREFIX = ".import-"               # a record that is being unpacked (transfer.py)

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def norm_folder(folder: str | os.PathLike) -> str:
    """Case- and separator-insensitive form of a folder path (used for ids and comparisons)."""
    return os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(folder))))


def batch_id(folder: str | os.PathLike) -> str:
    """slug(folder name, 40) + "-" + sha1(normcase(normpath(folder)))[:6], e.g. 2021-8-30-a1b2c3."""
    name = os.path.basename(os.path.normpath(os.fspath(folder))) or "batch"
    digest = hashlib.sha1(norm_folder(folder).encode("utf-8")).hexdigest()[:6]
    return f"{slug(name, 40)}-{digest}"


def batch_lock(batch_dir: str | os.PathLike) -> threading.RLock:
    """One re-entrant lock per batch folder: decisions.json is written by page saves, moves and
    remap_decisions, possibly from different threads."""
    key = os.path.normcase(os.path.abspath(os.fspath(batch_dir)))
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.RLock()
        return lock


# -- which photos a group has now --------------------------------------------------------------------
# results.json says which photos a group was made with; what the user did since then is in its decision:
#   deleted   paths of photos deleted on the review page
#   exclude   paths of photos taken out of the group ("不是这株")
#   added     photos (as in results.json) put in from another group
# A photo that was taken out and is in no other group is "set aside" (挪出的照片): it can be put into a
# group again, or be identified anew, which makes a new group that lists it.
def norm_path(p) -> str:
    return os.path.normcase(os.path.normpath(p)) if isinstance(p, str) and p else ""


def _paths(d: dict | None, key: str) -> set[str]:
    return {norm_path(p) for p in (d.get(key) or [] if isinstance(d, dict) else []) if isinstance(p, str)}


def members(group: dict, d: dict | None) -> list[dict]:
    """The photos that are in the group now: its own without those deleted or taken out, then those put in.
    The lists are about its own photos only: a photo put in may have the path of one of them."""
    out = _paths(d, "exclude") | _paths(d, "deleted")
    own = [p for p in group.get("photos") or [] if norm_path(p.get("path")) not in out]
    return own + [p for p in (d.get("added") or [] if isinstance(d, dict) else []) if isinstance(p, dict) and p.get("path")]


def origins(groups: Iterable[dict]) -> dict[str, tuple[dict, dict]]:
    """{normalized path: (the last group made with this photo, the photo)}. Photos that are set aside or
    deleted are booked in that group's decision."""
    out: dict[str, tuple[dict, dict]] = {}
    for g in sorted(groups, key=lambda g: g.get("id") or 0):
        for p in g.get("photos") or []:
            if p.get("path"):
                out[norm_path(p["path"])] = (g, p)
    return out


def _of(decisions: dict, g: dict) -> dict:
    d = decisions.get(str(g.get("id")))
    return d if isinstance(d, dict) else {}


def known_photos(groups: Iterable[dict], decisions: dict) -> list[dict]:
    """Every photo of the batch that is not deleted, once."""
    return [p for path, (g, p) in origins(groups).items() if path not in _paths(_of(decisions, g), "deleted")]


def aside_photos(groups: Iterable[dict], decisions: dict) -> list[dict]:
    """The photos that are set aside, by time; "gid" is the group they come from."""
    groups = list(groups)
    if not any(isinstance(d, dict) and d.get("exclude") for d in decisions.values()):
        return []
    here = {norm_path(p.get("path")) for g in groups for p in members(g, _of(decisions, g))}
    out = []
    for path, (g, p) in origins(groups).items():
        d = _of(decisions, g)
        if path in _paths(d, "exclude") and path not in _paths(d, "deleted") and path not in here:
            out.append({**p, "gid": g["id"]})
    return sorted(out, key=lambda p: (str(p.get("time") or ""), p["path"]))


def used_fps(group: dict) -> list[str]:
    """Fingerprints of the photos the group's candidates were worked out from."""
    return group.get("used") or [p.get("fp") for p in group.get("photos") or []]


def deleted_fps(groups: Iterable[dict], decisions: dict) -> set[str]:
    """Fingerprints of the photos that are deleted now (not those that came back in a later group)."""
    return {p.get("fp") for path, (g, p) in origins(groups).items() if path in _paths(_of(decisions, g), "deleted")}


def taken_out(group: dict, d: dict | None, deleted: set[str]) -> set[str]:
    """Fingerprints of photos the group was identified with that belong to another plant (not those that
    were only deleted, see deleted_fps: what they told about the plant stays true)."""
    then = {f for f in {*used_fps(group), *(group.get("plantnet_fps") or []), *((group.get("baidu") or {}).get("fps") or [])} if f}
    return then - {p.get("fp") for p in members(group, d)} - deleted


def photos_changed(group: dict, d: dict | None, deleted: set[str]) -> bool:
    """Photos were taken out of the group or put into it since it was identified."""
    return bool(taken_out(group, d, deleted) or {p.get("fp") for p in members(group, d)} - set(used_fps(group)))


# -- decisions.json (format identical to the old mover.py) ------------------------------------------
def read_decisions(batch_dir: str | os.PathLike, strict: bool = False) -> dict:
    """The review decisions ({} when there are none yet). The file may be busy for a moment (a page
    save, an indexer, antivirus): it is tried again. strict: whoever writes the decisions back must
    not go on from an empty state, so a file that stays unreadable raises PbiError."""
    path = Path(batch_dir) / "decisions.json"
    for delay in (0.05, 0.1, 0.2, 0.4, None):
        try:
            with open(path, encoding="utf-8-sig") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            if delay is not None and isinstance(exc, OSError):
                time.sleep(delay)
                continue
            log.warning("cannot read %s: %s", path, exc)
            if strict:
                raise PbiError("审核记录（decisions.json）暂时读不出来，这一步没有执行，请稍后再试",
                               detail=f"{path}: {exc}") from exc
            return {}


def write_decisions(batch_dir: str | os.PathLike, decisions: dict) -> None:
    write_json(Path(batch_dir) / "decisions.json", decisions)


def moved_group_ids(batch_dir: Path) -> set[str]:
    """Ids (as strings) of the groups that are finished: their photos have been moved, or all of them
    were deleted on the review page. A run leaves these alone."""
    return {gid for gid, d in read_decisions(batch_dir).items() if decision_state(d) in FINISHED}


def decision_state(d: dict | None) -> str:
    """moved | deleted (no photo left: deleted or taken out) | selected | skip | none for one decision."""
    if not isinstance(d, dict):
        return "none"
    if d.get("applied"):
        return "moved"
    if d.get("gone"):
        return "deleted"
    choice = str(d.get("choice") or "")
    if choice == "skip":
        return "skip"
    if choice.startswith("cand:") or (choice == "other" and d.get("sci")):
        return "selected"
    return "none"


def remap_decisions(batch_dir: Path, groups: list[dict], resolver) -> None:
    """Keep earlier review decisions valid when groups are re-identified: candidate choices are
    stored by position, so point them at the same species' new position (ported as is)."""
    path = Path(batch_dir) / "decisions.json"
    if not groups or not path.exists():
        return
    by_id = {str(g["id"]): g for g in groups}
    with batch_lock(batch_dir):
        decisions = read_decisions(batch_dir, strict=True)
        changed = False
        for gid, d in decisions.items():
            if (not isinstance(d, dict) or not str(d.get("choice", "")).startswith("cand:")
                    or gid not in by_id or d.get("applied")):
                continue
            keys = _keys(resolver, d.get("sci", ""))
            cands = by_id[gid].get("candidates") or []
            idx = next((i for i, c in enumerate(cands) if _keys(resolver, c.get("sci", "")) & keys), None)
            new_choice = f"cand:{idx}" if idx is not None else "other"
            if new_choice != d.get("choice") or (idx is not None and d.get("target") != cands[idx].get("target")):
                d["choice"] = new_choice
                if idx is None:
                    d["auto"] = d.get("cn") or ""       # the page: this Chinese name belongs to this species
                if idx is not None:
                    d["target"] = cands[idx].get("target", "")
                    d["cn"] = cands[idx].get("cn") or d.get("cn", "")
                changed = True
        if changed:
            write_decisions(batch_dir, decisions)


def _keys(resolver, name: str) -> set:
    if not name:
        return set()
    try:
        return set(resolver.same_species_keys(name))
    except Exception:  # resolver unavailable: fall back to the plain name
        return {"n:" + name}


# -- summaries -------------------------------------------------------------------------------------
def pending_lists(groups: Iterable[dict]) -> dict[str, list[int]]:
    """{"plantnet": [gid…], "baidu": [gid…], "botclip": [gid…], "llm": [gid…]} from the groups' status fields."""
    out: dict[str, list[int]] = {s: [] for s in PENDING_SOURCES}
    for g in groups:
        status = g.get("status") or {}
        for s in PENDING_SOURCES:
            if status.get(s) == "pending":
                out[s].append(g["id"])
    return out


def _waiting(pending_ids: dict, decisions: dict) -> dict:
    """The groups that wait for at least one source and are not finished: {"pending_groups": how many,
    "pending_by": {"plantnet,llm": how many wait for just these sources}}."""
    by: dict[int, list[str]] = {}
    for s in PENDING_SOURCES:
        for i in pending_ids.get(s) or []:
            if decision_state(decisions.get(str(i))) not in FINISHED:
                by.setdefault(i, []).append(s)
    return {"pending_groups": len(by), "pending_by": dict(Counter(",".join(v) for v in by.values()))}


def summarize(batch_id_: str, results: dict, decisions: dict | None = None) -> dict:
    """batch.json content for a results dict (SPEC 4.12). Deleted photos, and groups that have none
    left, are not counted."""
    all_groups = results.get("groups") or []
    decisions = decisions or {}

    def of(g) -> dict:
        return _of(decisions, g)

    groups = [g for g in all_groups if decision_state(of(g)) != "deleted"]
    states = [decision_state(of(g)) for g in groups]
    folder = results.get("folder", "")
    pending = pending_lists(groups)
    aside = aside_photos(all_groups, decisions)
    n_photos = sum(len(members(g, of(g))) for g in groups) + len(aside)
    return {
        "batch_id": batch_id_,
        "name": os.path.basename(os.path.normpath(folder)) if folder else batch_id_,
        "folder": folder,
        "created": results.get("created", ""),
        "updated": results.get("updated", ""),
        "groups": len(groups),
        "conf": {k: sum(1 for g in groups if g.get("confidence") == k) for k in CONF_LEVELS},
        "moved": states.count("moved"),
        "decided": states.count("moved") + states.count("selected"),
        "photos": n_photos or int(results.get("n_photos") or 0),
        "aside": len(aside),        # photos taken out of their group and in no other one
        "draft": bool(results.get("draft")) and not all_groups,  # saved, identification not started
        "pending": {s: sum(decision_state(decisions.get(str(i))) not in FINISHED for i in v) for s, v in pending.items()},
        "pending_ids": pending,
        **_waiting(pending, decisions),
        "incomplete": bool(results.get("incomplete", False)),
        "identify_left": bool(results.get("identify_left", False)),     # ... of the identification, not only of the grouping
        # a batch of the old scripts has its sources only at the top
        "settings": {**(results.get("settings") or {}), **({"sources": results["sources"]} if results.get("sources") and not (results.get("settings") or {}).get("sources") else {})},
    }


class BatchStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.simplify_cn: Callable[[], bool] = lambda: True     # setting names.simplify_cn (app.py)

    # -- ids and folders ---------------------------------------------------------------------------
    def dir(self, batch_id: str) -> Path:
        """<root>/<batch_id>; the id must match BATCH_ID_RE and stay inside root (NotFound otherwise).
        The folder itself need not exist yet."""
        if not isinstance(batch_id, str) or not _BATCH_ID.match(batch_id) or batch_id in (".", ".."):
            raise NotFound("批次不存在")
        root = self.root.resolve()
        path = (root / batch_id).resolve()
        if path.parent != root:
            raise NotFound("批次不存在")
        return path

    def exists(self, batch_id: str) -> bool:
        try:
            d = self.dir(batch_id)
        except NotFound:
            return False
        return (d / "results.json").is_file() or (d / "batch.json").is_file()

    def _existing(self, batch_id: str) -> Path:
        d = self.dir(batch_id)
        if not ((d / "results.json").is_file() or (d / "batch.json").is_file()):
            raise NotFound("批次不存在", detail=batch_id)
        return d

    def find_by_folder(self, folder) -> str | None:
        """The batch already made for this folder, if any (one folder = one batch)."""
        target = norm_folder(folder)
        guess = batch_id(folder)
        if self._folder_of(guess) == target:
            return guess
        for d in self._batch_dirs():
            if d.name != guess and self._folder_of(d.name) == target:
                return d.name
        return None

    def new_id(self, folder) -> str:
        """batch_id(folder); in the (unlikely) case that id is taken by another folder, a numeric
        suffix keeps them apart."""
        base = batch_id(folder)
        target = norm_folder(folder)
        bid, n = base, 2
        while self.exists(bid) and self._folder_of(bid) != target:
            bid, n = f"{base}-{n}", n + 1
        return bid

    def _folder_of(self, bid: str) -> str | None:
        try:
            d = self.dir(bid)
        except NotFound:
            return None
        info = read_json(d / "batch.json")
        if not isinstance(info, dict) or not info.get("folder"):
            info = read_json(d / "results.json")
        if isinstance(info, dict) and info.get("folder"):
            return norm_folder(info["folder"])
        return None

    def _batch_dirs(self) -> list[Path]:
        try:
            entries = sorted(self.root.iterdir())
        except OSError:
            return []
        return [d for d in entries if d.is_dir() and _BATCH_ID.match(d.name) and not d.name.startswith(TMP_PREFIX)
                and ((d / "batch.json").is_file() or (d / "results.json").is_file())]

    # -- listing -----------------------------------------------------------------------------------
    def list(self) -> list[dict]:
        """batch.json of every batch, most recently updated first."""
        out = []
        for d in self._batch_dirs():
            try:
                out.append(self.summary(d.name))
            except PbiError:
                continue
            except Exception:
                log.exception("cannot summarize batch %s", d.name)
        out.sort(key=lambda s: str(s.get("updated") or ""), reverse=True)
        return out

    def summary(self, batch_id: str) -> dict:
        """batch.json (rebuilt from results.json when missing); "moved"/"decided" always reflect the
        current decisions.json, since moves happen between pipeline saves."""
        d = self._existing(batch_id)
        info = read_json(d / "batch.json")
        decisions = read_decisions(d)
        if not isinstance(info, dict) or "groups" not in info:
            results = read_json(d / "results.json")
            if not isinstance(results, dict):
                raise NotFound("批次记录已损坏", detail=batch_id)
            return summarize(batch_id, results, decisions)
        if "aside" not in info:         # written by an early test version
            info = summarize(batch_id, read_json(d / "results.json") or {}, decisions) if (d / "results.json").is_file() else info
        info = dict(info)
        states = [decision_state(v) for v in decisions.values()]
        info["moved"] = states.count("moved")
        info["decided"] = states.count("moved") + states.count("selected")
        if isinstance(info.get("pending_ids"), dict):        # groups moved since then no longer wait
            info["pending"] = {s: sum(decision_state(decisions.get(str(i))) not in FINISHED for i in v or [])
                               for s, v in info["pending_ids"].items()}
            info.update(_waiting(info["pending_ids"], decisions))
        info["batch_id"] = batch_id
        return info

    # -- results / decisions ----------------------------------------------------------------------
    def load_results(self, batch_id: str) -> dict:
        d = self._existing(batch_id)
        results = read_json(d / "results.json")
        if not isinstance(results, dict):
            raise NotFound("这个批次还没有识别结果", detail=batch_id)
        results.setdefault("groups", [])
        if self.simplify_cn():
            tidy_results(results)
        return results

    def save_results(self, batch_id: str, results: dict) -> None:
        """Atomically write results.json (pending lists recomputed from the groups' status) and
        rewrite batch.json."""
        d = self.dir(batch_id)
        d.mkdir(parents=True, exist_ok=True)
        results.setdefault("schema", 2)
        results.setdefault("app_version", __version__)
        results["batch_id"] = batch_id
        results.setdefault("created", now_iso())
        results.setdefault("updated", now_iso())
        results.setdefault("groups", [])
        results["pending"] = pending_lists(results["groups"])
        with batch_lock(d):         # the review page's actions rewrite batch.json too
            write_json(d / "results.json", results)
            write_json(d / "batch.json", summarize(batch_id, results, read_decisions(d)))

    def refresh_summary(self, batch_id: str) -> None:
        """Rewrite batch.json after photos were deleted, restored or regrouped on the review page."""
        d = self._existing(batch_id)
        with batch_lock(d):
            results = read_json(d / "results.json")
            if isinstance(results, dict):
                write_json(d / "batch.json", summarize(batch_id, results, read_decisions(d)))

    def load_decisions(self, batch_id: str) -> dict:
        return read_decisions(self._existing(batch_id))

    def thumbs_dir(self, batch_id: str) -> Path:
        return self.dir(batch_id) / "thumbs"

    def delete(self, batch_id: str) -> None:
        """Remove the batch record only (results, decisions, thumbnails); photos are untouched."""
        d = self._existing(batch_id)
        with batch_lock(d):
            shutil.rmtree(d, onexc=_rm_readonly)
        log.info("batch %s deleted", batch_id)


def _rm_readonly(func, path, _exc) -> Any:
    try:
        os.chmod(path, 0o666)
        func(path)
    except OSError:
        log.warning("cannot remove %s", path)
