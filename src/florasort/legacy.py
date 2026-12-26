"""Import the data of the old plant-id tool (SPEC 5.3, P1): `florasort-cli import-legacy DIR`.

Everything is read-only on the old side; nothing is moved or deleted, and the old config.json
(which holds API keys) is never opened. What is taken over:

  gbif_names.json / zh_names.json / taxonclean.json   -> cache.sqlite (gbif / inat_zh / taxonclean)
  lists/*.txt                                         -> checklists
  runs/<name>/ (results, decisions, moves.csv, thumbs) -> batches (skipped when the folder has one)
  plantnet_cache/*.json                               -> cache.sqlite "plantnet", re-keyed by photo
                                                         fingerprints (only while the photos exist)
  botclip_cache/*.json                                -> cache.sqlite "botclip", matched to known
                                                         photos by "name|size" as the old tool did
  archive_emb.npz / photo_emb_cache.npz               -> emb_bioclip-2.sqlite (keyed by fingerprint)

Photos that are only in the cloud (OneDrive placeholders) are skipped, never downloaded.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__, imaging
from .batches import read_decisions, write_decisions
from .cache import EmbedCache
from .errors import BadInput, Cancelled, PbiError
from .fsutil import now_iso, read_json
from .paths import is_cloud_only, long_path

log = logging.getLogger(__name__)

LEGACY_MODEL = "bioclip-2"              # every old embedding was made with BioCLIP 2
LEGACY_DIM = 768
NAME_FILES = (("gbif_names.json", "gbif"), ("zh_names.json", "inat_zh"), ("taxonclean.json", "taxonclean"))
EMB_FILES = ("archive_emb.npz", "photo_emb_cache.npz")
PN_NB = (3, 5, 10, 20, 1, 2, 4)        # nb-results values the old tool may have used
PN_LANGS = ("zh", "en", "fr")
THUMB_RE = re.compile(r"^[0-9a-f]{16}\.jpg$")
STAGES = [("names", "名称缓存"), ("checklists", "名录"), ("runs", "批次"), ("plantnet", "Pl@ntNet 缓存"),
          ("botclip", "Bot.CLIP 缓存"), ("embeddings", "图像特征")]

try:  # owned by sources/plantnet.py; the formula is fixed by SPEC 4.6
    from .sources.plantnet import cache_key as _pn_cache_key
except ImportError:  # pragma: no cover
    def _pn_cache_key(fps, project, nb_results, lang, related_images) -> str:
        params = {"nb-results": int(nb_results), "lang": lang,
                  "include-related-images": "true" if related_images else "false"}
        return hashlib.sha1(json.dumps([sorted(fps), project, params]).encode("utf-8")).hexdigest()


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _legacy_time(value) -> str:
    """Old "20261028-2002" stamps -> ISO; ISO strings pass through."""
    s = str(value or "").strip()
    for fmt in ("%Y%m%d-%H%M", "%Y%m%d-%H%M%S"):
        try:
            return datetime.strptime(s, fmt).isoformat()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(s).replace(microsecond=0).isoformat()
    except ValueError:
        return ""


# -- reading the old .npz files without unpickling arbitrary objects ----------------------------------
class _ArrayUnpickler(pickle.Unpickler):
    """np.save stores object arrays (here: lists of paths) as pickles; only the three numpy
    callables needed to rebuild a plain ndarray are allowed."""

    _ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"不允许的对象：{module}.{name}")


def _read_member(z: zipfile.ZipFile, name: str) -> np.ndarray:
    with z.open(name) as fh:
        version = np.lib.format.read_magic(fh)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        _shape, _fortran, dtype = read_header(fh)
        if dtype.hasobject:
            arr = _ArrayUnpickler(fh).load()
            if not isinstance(arr, np.ndarray):
                raise BadInput(f"{name} 的内容不是数组")
            return arr
    with z.open(name) as fh:   # plain numeric / string array
        return np.lib.format.read_array(fh, allow_pickle=False)


def load_embedding_npz(path: Path) -> tuple[list[str], np.ndarray]:
    """(paths, emb float32 [n, D]) from an old archive_emb.npz / photo_emb_cache.npz."""
    with zipfile.ZipFile(path) as z:
        members = set(z.namelist())
        if not {"paths.npy", "emb.npy"} <= members:
            raise BadInput(f"{path.name} 里缺少 paths 或 emb")
        paths = [str(p) for p in _read_member(z, "paths.npy").tolist()]
        emb = np.asarray(_read_member(z, "emb.npy"), dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(paths):
        raise BadInput(f"{path.name} 的形状不对：{emb.shape}，{len(paths)} 个路径")
    return paths, emb


def _data_dirs(plant_id_dir: str) -> tuple[Path, Path | None]:
    """(data dir, lists dir) for the old tool's folder (or its data folder itself)."""
    root = Path(str(plant_id_dir or "").strip().strip('"'))
    markers = ("runs", "plantnet_cache", "gbif_names.json", "archive_emb.npz")
    for data in (root / "data", root):
        if data.is_dir() and any((data / m).exists() for m in markers):
            # plant-id keeps "lists" next to "data" (either folder may be given)
            lists = next((d for d in (data.parent / "lists", data / "lists") if d.is_dir()), None)
            return data, lists
    raise BadInput(f"这里没有旧 plant-id 的数据（data 文件夹）：{root}")


def import_legacy(plant_id_dir: str, ctx, job) -> dict:
    """Take over the old tool's caches, checklists, runs and embeddings (see module doc)."""
    data, lists = _data_dirs(plant_id_dir)
    return _Importer(ctx, data, lists, job).run()


class _Importer:
    def __init__(self, ctx, data: Path, lists: Path | None, job):
        self.ctx, self.data, self.lists, self.job = ctx, data, lists, job
        self.kv = ctx.kv
        self.fps: dict[str, str | None] = {}       # normalized path -> fingerprint (None: unavailable)
        self.moved: dict[str, str] = {}             # normalized old path -> where the old mover put it
        self.run_photos: list[str] = []
        self.pn_paths: list[str] = []
        self._runs: list[tuple[Path, dict]] = []
        self.projects: set[str] = {"k-china", "all"}
        self.report: dict = {"source": str(data), "names": {}, "checklists": [], "batches": [],
                             "plantnet": {}, "botclip": {}, "embeddings": {}}
        lib = getattr(ctx, "library", None)
        try:
            for p in (lib.photos if lib else []) or []:
                if p.get("path") and p.get("fp"):
                    self.fps[_norm(p["path"])] = p["fp"]
        except Exception:   # library unavailable: fingerprints are computed instead
            pass

    # -- helpers -------------------------------------------------------------------------------------
    def _current(self, path: str) -> str | None:
        """Where an old photo is now: in place, or where the old mover moved it."""
        for p in (path, self.moved.get(_norm(path))):
            if p and os.path.isfile(long_path(p)):
                return p
        return None

    def _fp(self, path: str) -> str | None:
        cur = self._current(path)
        if cur is None:
            return None
        key = _norm(cur)
        if key in self.fps:
            return self.fps[key]
        fp = None
        if not is_cloud_only(cur):
            try:
                fp = imaging.fingerprint(cur)
            except OSError:
                fp = None
        self.fps[key] = fp
        if _norm(path) != key:
            self.fps.setdefault(_norm(path), fp)
        return fp

    def _put_new(self, ns: str, items: dict) -> int:
        """Store items whose keys are not cached yet; returns how many were added."""
        if not items:
            return 0
        existing = self.kv.get_many(ns, list(items))
        new = {k: v for k, v in items.items() if k not in existing}
        if new:
            self.kv.put_many(ns, new)
        return len(new)

    # -- run -----------------------------------------------------------------------------------------
    def run(self) -> dict:
        job = self.job
        if hasattr(job, "plan"):
            job.plan(STAGES)
        self._scan_runs()
        self.names()
        cl_map = self.checklists()
        self.runs(cl_map)
        self.plantnet()
        npz = self._load_npz()
        self.botclip(npz)
        self.embeddings(npz)
        return self.report

    def _scan_runs(self) -> None:
        """First pass over the old runs: moved photos and the Pl@ntNet projects used."""
        runs = self.data / "runs"
        if not runs.is_dir():
            return
        for d in sorted(p for p in runs.iterdir() if p.is_dir()):
            r = read_json(d / "results.json")
            if not isinstance(r, dict) or not r.get("folder"):
                continue
            self._runs.append((d, r))
            if r.get("project") and r["project"] != "none":
                self.projects.add(str(r["project"]))
            for g in r.get("groups") or []:
                self.run_photos.extend(p["path"] for p in g.get("photos") or [] if p.get("path"))
            for dec in read_decisions(d).values():
                for pair in (dec.get("moved") or []) if isinstance(dec, dict) else []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        self.moved[_norm(pair[0])] = pair[1]

    def names(self) -> None:
        job = self.job
        job.stage("names", "名称缓存", total=len(NAME_FILES))
        checks = {"gbif": lambda v: isinstance(v, dict) and "error" not in v,
                  "inat_zh": lambda v: isinstance(v, str),
                  "taxonclean": lambda v: isinstance(v, dict)}
        for fname, ns in NAME_FILES:
            job.check()
            d = read_json(self.data / fname)
            n = 0
            if isinstance(d, dict):
                n = self._put_new(ns, {k: v for k, v in d.items() if isinstance(k, str) and k and checks[ns](v)})
            self.report["names"][ns] = n
            job.progress(inc=1, message=f"{fname}：新增 {n} 条")

    def checklists(self) -> dict[str, str]:
        """{file stem: checklist id} for lists/*.txt (imported once; existing names are reused)."""
        job, store = self.job, getattr(self.ctx, "checklists", None)
        files = sorted(f for f in self.lists.glob("*.txt") if not f.name.lower().startswith("readme")) \
            if self.lists else []
        job.stage("checklists", "名录", total=len(files))
        if not files:
            return {}
        if not store:
            job.warn("名录组件不可用，旧名录没有导入")
            return {}
        try:
            existing = {c.get("name"): c.get("id") for c in store.list()}
        except PbiError:
            existing = {}
        out: dict[str, str] = {}
        for f in files:
            job.check()
            if f.stem in existing:
                out[f.stem] = existing[f.stem]
                self.report["checklists"].append({"file": f.name, "id": existing[f.stem], "status": "exists"})
            else:
                try:
                    rep = store.import_bytes(f.read_bytes(), f.name, f.stem)
                    out[f.stem] = rep["id"]
                    self.report["checklists"].append({"file": f.name, "id": rep["id"], "status": "imported",
                                                      "species": rep.get("species")})
                except (PbiError, OSError) as exc:
                    job.warn(f"名录 {f.name} 导入失败：{getattr(exc, 'message', exc)}")
            job.progress(inc=1)
        return out

    def runs(self, cl_map: dict[str, str]) -> None:
        job, store = self.job, self.ctx.batches
        job.stage("runs", "批次", total=len(self._runs))
        for d, r in self._runs:
            job.check()
            folder = r["folder"]
            bid = store.find_by_folder(folder)
            if bid:
                self.report["batches"].append({"run": d.name, "batch_id": bid, "status": "exists"})
                job.progress(inc=1)
                continue
            bid = store.new_id(folder)
            bdir = store.dir(bid)
            bdir.mkdir(parents=True, exist_ok=True)
            decisions = read_decisions(d)
            if decisions:
                write_decisions(bdir, decisions)
            if (d / "moves.csv").is_file():
                shutil.copy2(d / "moves.csv", bdir / "moves.csv")
            n_thumbs = self._copy_thumbs(d / "thumbs", bdir / "thumbs")
            results = self._convert(d.name, r, bid, cl_map)
            store.save_results(bid, results)
            self.report["batches"].append({"run": d.name, "batch_id": bid, "status": "imported",
                                           "groups": len(results["groups"]), "thumbs": n_thumbs})
            job.progress(inc=1, message=f"{d.name} -> {bid}")

    @staticmethod
    def _copy_thumbs(src: Path, dst: Path) -> int:
        if not src.is_dir():
            return 0
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in src.iterdir():
            if f.is_file() and THUMB_RE.match(f.name) and not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
                n += 1
        return n

    def _convert(self, run_name: str, r: dict, bid: str, cl_map: dict[str, str]) -> dict:
        """Old results.json -> schema 2 (a superset: every old field is kept)."""
        top_sources = list(r.get("sources") or [])
        pn_used = "Pl@ntNet" in top_sources
        groups = []
        for g in r.get("groups") or []:
            g = dict(g)
            pn_err = g.get("plantnet_error") or ""
            g.setdefault("status", {"plantnet": ("error" if pn_err else "done") if pn_used else "off",
                                    "bioclip": "done", "botclip": "off"})
            g.setdefault("errors", {"plantnet": pn_err, "botclip": ""})
            g.setdefault("plantnet_error", pn_err)
            g.setdefault("calibrated", "图库学习" not in (g.get("sources") or {}))
            photos = []
            for p in g.get("photos") or []:
                p = dict(p)
                if not p.get("fp") and p.get("path"):
                    fp = self._fp(p["path"])
                    if fp:
                        p["fp"] = fp
                p.setdefault("gps", None)
                photos.append(p)
            g["photos"] = photos
            g["candidates"] = [{"cn_source": "", "in_checklist": None, **c} for c in g.get("candidates") or []]
            groups.append(g)
        cl_path = r.get("checklist")
        cl_stem = Path(str(cl_path)).stem if cl_path else None
        created = _legacy_time(r.get("created")) or now_iso()
        settings = {"checklist_id": cl_map.get(cl_stem) if cl_stem else None, "checklist_name": cl_stem,
                    "project": r.get("project") or "none", "model_id": LEGACY_MODEL, "layer_id": None,
                    "botclip_mode": "off", "use_bioclip": True,
                    "grouping": {"gap_s": 45, "min_sim": 0.6, "max_n": 5, "similarity": "bioclip"},
                    "sources": [], "legacy_run": run_name}
        return {"schema": 2, "app_version": __version__, "batch_id": bid, "folder": r["folder"],
                "created": created, "updated": _legacy_time(r.get("updated")) or created, "incomplete": False,
                "settings": settings, "project": r.get("project"), "checklist": cl_stem,
                "learn": bool(r.get("learn")), "sources": top_sources, "groups": groups,
                "imported_from": run_name}

    # -- caches ----------------------------------------------------------------------------------------
    def _pn_params(self, name: str, paths: list[str]) -> tuple[str, int, str, bool] | None:
        """Which (project, nb-results, lang, related images) produced an old cache file name."""
        variants = (sorted(_norm(p) for p in paths), sorted(paths))
        for keys in variants:
            for project in sorted(self.projects):
                for nb in PN_NB:
                    for lang in PN_LANGS:
                        for rel in ("true", "false"):
                            src = json.dumps([keys, project, {"nb-results": nb, "lang": lang,
                                                              "include-related-images": rel}], ensure_ascii=False)
                            if hashlib.sha1(src.encode("utf-8")).hexdigest() == name:
                                return project, nb, lang, rel == "true"
        return None

    def plantnet(self) -> None:
        job = self.job
        files = sorted((self.data / "plantnet_cache").glob("*.json"))
        job.stage("plantnet", "Pl@ntNet 缓存", total=len(files))
        items: dict[str, dict] = {}
        unmatched = missing = 0
        for f in files:
            job.check()
            job.progress(inc=1)
            d = read_json(f)
            paths = d.get("_paths") if isinstance(d, dict) else None
            if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
                unmatched += 1
                continue
            paths = paths[:5]
            self.pn_paths.extend(paths)
            params = self._pn_params(f.stem, paths)
            if params is None:
                unmatched += 1
                continue
            fps = [self._fp(p) for p in paths]
            if not all(fps):
                missing += 1
                continue
            project, nb, lang, rel = params
            value = {k: v for k, v in d.items() if k != "_paths"}
            value["_fps"] = fps
            items[_pn_cache_key(fps, project, nb, lang, rel)] = value
        added = self._put_new("plantnet", items)
        self.report["plantnet"] = {"files": len(files), "imported": added, "already": len(items) - added,
                                   "photos_missing": missing, "unmatched": unmatched}
        if missing:
            job.warn(f"{missing} 条 Pl@ntNet 旧缓存对应的照片已找不到或只在云端，未迁移")

    def _load_npz(self) -> list[tuple[str, list[str], np.ndarray]]:
        out = []
        for name in EMB_FILES:
            path = self.data / name
            if not path.is_file():
                continue
            try:
                paths, emb = load_embedding_npz(path)
            except (BadInput, OSError, ValueError, pickle.UnpicklingError, zipfile.BadZipFile) as exc:
                self.job.warn(f"{name} 无法读取：{getattr(exc, 'message', exc)}")
                continue
            out.append((name, paths, emb))
        return out

    def botclip(self, npz) -> None:
        """Old Bot.CLIP answers were cached by "<file name>|<size>"; match them to known photos."""
        job = self.job
        names = {f.stem: f for f in (self.data / "botclip_cache").glob("*.json")}
        candidates = list(dict.fromkeys(self.run_photos + self.pn_paths
                                        + [p for _, paths, _ in npz for p in paths]))
        job.stage("botclip", "Bot.CLIP 缓存", total=len(candidates) if names else 0)
        items: dict[str, list] = {}
        if names:
            for i, path in enumerate(candidates):
                if i % 200 == 0:
                    job.check()
                    job.progress(done=i)
                cur = self._current(path)
                if cur is None:
                    continue
                try:
                    size = os.path.getsize(long_path(cur))
                except OSError:
                    continue
                key = hashlib.sha1(f"{os.path.basename(path)}|{size}".encode("utf-8")).hexdigest()
                f = names.get(key)
                if f is None:
                    continue
                value = read_json(f)
                fp = self._fp(path)
                if isinstance(value, list) and fp:
                    items[fp] = value
            job.progress(done=len(candidates))
        added = self._put_new("botclip", items)
        self.report["botclip"] = {"files": len(names), "matched": len(items), "imported": added}

    def embeddings(self, npz) -> None:
        job = self.job
        total = sum(len(paths) for _, paths, _ in npz)
        job.stage("embeddings", "图像特征", total=total)
        report = {"model_id": LEGACY_MODEL, "files": [name for name, _, _ in npz], "imported": 0,
                  "already": 0, "unavailable": 0}
        if not npz:
            self.report["embeddings"] = report
            return
        try:
            cache = EmbedCache(self.ctx.paths.cache, LEGACY_MODEL, dim=LEGACY_DIM)
        except PbiError as exc:
            job.warn(f"图像特征没有迁移：{exc.message}")
            self.report["embeddings"] = report
            return
        try:
            done = 0
            for name, paths, emb in npz:
                if emb.shape[1] != LEGACY_DIM:
                    job.warn(f"{name} 的特征维度是 {emb.shape[1]}，不是 BioCLIP 2 的 {LEGACY_DIM}，已跳过")
                    done += len(paths)
                    continue
                for start in range(0, len(paths), 256):
                    job.check()
                    chunk = range(start, min(start + 256, len(paths)))
                    keys, rows = [], []
                    for i in chunk:
                        fp = self._fp(paths[i])
                        if fp is None:
                            report["unavailable"] += 1
                        elif fp not in keys:
                            keys.append(fp)
                            rows.append(i)
                    if keys:
                        _vecs, found = cache.get_many(keys)
                        new = [(k, r) for k, r, f in zip(keys, rows, found) if not f]
                        report["already"] += len(keys) - len(new)
                        if new:
                            vecs = emb[[r for _, r in new]]
                            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                            cache.put_many([k for k, _ in new], vecs / np.where(norms > 0, norms, 1.0))
                            report["imported"] += len(new)
                    done += len(chunk)
                    job.progress(done=done, message=f"{name}：{done}/{total}")
        except Cancelled:
            raise
        finally:
            try:
                cache.close()
            except Exception:
                pass
        if report["unavailable"]:
            job.warn(f"{report['unavailable']} 张旧图库照片已不在原位置或只在云端，它们的特征没有迁移")
        self.report["embeddings"] = report
