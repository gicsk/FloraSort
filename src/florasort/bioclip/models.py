"""Local BioCLIP model packs (SPEC 4.7 / 5.4 / 8.4).

The registry is resources/models.json ({"models": [...], "url_templates": {...}}); an installed pack
is models\\<id>\\ with model.json, open_clip_config.json, the weights file, tol_plants_f16.npy and
tol_plants.json. install() downloads into models\\.partial\\<id>\\ (resumable), cuts the plant
subset out of the Tree-of-Life embeddings, writes model.json and then swaps the folder into place.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from ..errors import BadInput, Conflict, NotFound, PbiError
from ..fsutil import now_iso, read_json, write_json
from . import download as dl
from .localfiles import LocalFiles, copy_pack, link_or_copy
from .tol import TOL_JSON, TOL_NPY, build_plant_subset

log = logging.getLogger(__name__)

MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
WEIGHT_FILES = ("open_clip_model.safetensors", "open_clip_pytorch_model.safetensors",
                "open_clip_pytorch_model.bin", "open_clip_pytorch_model.pth")
CONFIG_FILE = "open_clip_config.json"
MANIFEST = "model.json"
PARTIAL = ".partial"
TRASH = ".trash"
RAW = "raw"
DEFAULT_ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]
DEFAULT_TEMPLATES = {"model": "{endpoint}/{repo}/resolve/{revision}/{file}",
                     "dataset": "{endpoint}/datasets/{repo}/resolve/{revision}/{file}"}
_MB = 1024 * 1024
INSTALL_STAGES = [("download", "下载模型文件"), ("subset", "切出植物子集"), ("finish", "写入模型包"),
                  ("verify", "加载模型自检")]


def _dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _rmtree(path: Path) -> None:
    """Remove a folder: rename it aside first so a half-deleted pack never looks installed."""
    if not path.exists():
        return
    trash = path.parent / f"{TRASH}-{path.name}-{uuid.uuid4().hex[:6]}"
    try:
        os.replace(path, trash)
    except OSError:
        trash = path
    shutil.rmtree(trash, ignore_errors=True)
    if trash.exists():
        log.warning("could not fully remove %s", trash)


class ModelManager:
    def __init__(self, models_dir: Path, registry: Path, config, session_factory):
        self.models_dir = Path(models_dir)
        self.registry_path = Path(registry)
        self.config = config
        self.session_factory = session_factory
        self.verifier: Callable[[str, object], dict] | None = None   # set by BioclipEngine (self-test)
        self._lock = threading.Lock()
        self._installing: set[str] = set()
        self._data: dict | None = None
        self.local = LocalFiles(self.models_dir)

    # ------------------------------------------------------------------------- registry
    def _registry_data(self) -> dict:
        if self._data is None:
            data = read_json(self.registry_path, None)
            if isinstance(data, list):
                data = {"models": data}
            if not isinstance(data, dict):
                log.warning("model registry %s missing or unreadable", self.registry_path)
                data = {"models": []}
            data["models"] = [m for m in data.get("models") or [] if isinstance(m, dict) and m.get("id")]
            self._data = data
        return self._data

    def registry(self) -> list[dict]:
        return [dict(m) for m in self._registry_data()["models"]]

    def entry(self, model_id: str) -> dict:
        """Registry entry, or the installed model.json for a pack the registry does not know."""
        self._check_id(model_id)
        for m in self._registry_data()["models"]:
            if m["id"] == model_id:
                return dict(m)
        manifest = read_json(self.models_dir / model_id / MANIFEST, None)
        if isinstance(manifest, dict) and manifest.get("id") == model_id:
            return manifest
        raise NotFound(f"没有这个模型：{model_id}")

    def name(self, model_id: str) -> str:
        """What the user reads: "BioCLIP 2.5" for bioclip-2.5."""
        try:
            return self.entry(model_id).get("short_title") or model_id
        except PbiError:
            return model_id

    def default_model(self) -> str | None:
        data = self._registry_data()
        if data.get("default_model"):
            return data["default_model"]
        return next((m["id"] for m in data["models"] if m.get("default")), None)

    @staticmethod
    def _check_id(model_id: str) -> None:
        if not isinstance(model_id, str) or not MODEL_ID_RE.match(model_id) or model_id in (".", ".."):
            raise NotFound(f"没有这个模型：{model_id}")

    # ------------------------------------------------------------------------- state
    def model_dir(self, model_id: str) -> Path:
        self._check_id(model_id)
        return self.models_dir / model_id

    def partial_dir(self, model_id: str) -> Path:
        self._check_id(model_id)
        return self.models_dir / PARTIAL / model_id

    def is_installed(self, model_id: str) -> bool:
        try:
            d = self.model_dir(model_id)
        except NotFound:
            return False
        if not (d / MANIFEST).is_file() or not (d / CONFIG_FILE).is_file():
            return False
        if not (d / TOL_NPY).is_file() or not (d / TOL_JSON).is_file():
            return False
        return any((d / f).is_file() for f in WEIGHT_FILES)

    def installed(self) -> list[str]:
        """Installed packs: registry order first, then unknown packs with a valid model.json."""
        ids = [m["id"] for m in self._registry_data()["models"] if self.is_installed(m["id"])]
        if self.models_dir.is_dir():
            for d in sorted(self.models_dir.iterdir()):
                if d.is_dir() and not d.name.startswith(".") and d.name not in ids and MODEL_ID_RE.match(d.name):
                    man = read_json(d / MANIFEST, None)
                    if isinstance(man, dict) and man.get("id") == d.name and self.is_installed(d.name):
                        ids.append(d.name)
        return ids

    def active(self) -> str | None:
        """config.bioclip.active_model when installed; when it is unset or not installed, the
        registry default (or the first installed pack) if one is installed."""
        installed = self.installed()
        want = self.config.get("bioclip.active_model")
        if want in installed:
            return want
        if not installed:
            return None
        default = self.default_model()
        return default if default in installed else installed[0]

    def activate(self, model_id: str) -> None:
        if not self.is_installed(model_id):
            raise PbiError(f"模型 {model_id} 还没有安装", code="MODEL_NOT_INSTALLED")
        self.config.update({"bioclip": {"active_model": model_id}})
        log.info("active model -> %s", model_id)

    set_active = activate

    def manifest(self, model_id: str) -> dict:
        d = self.model_dir(model_id)
        data = read_json(d / MANIFEST, None)
        if not isinstance(data, dict):
            raise PbiError(f"模型 {model_id} 还没有安装", code="MODEL_NOT_INSTALLED", detail=str(d))
        return data

    def gallery_params(self, model_id: str):
        """The model's calibration. The registry wins for the models it lists, so a recalibration
        shipped with a new version reaches packs installed earlier (their model.json keeps the
        block of the day they were installed); model.json is used for packs the registry lacks."""
        from ..fusion import GalleryParams
        block = None
        known = any(m["id"] == model_id for m in self._registry_data()["models"])
        if known:
            block = self.entry(model_id).get("fusion")
        if not isinstance(block, dict):
            try:
                block = self.manifest(model_id).get("fusion")
            except PbiError:
                block = None
        return GalleryParams.from_dict(block if isinstance(block, dict) else {"calibrated": False})

    def installing(self) -> list[str]:
        with self._lock:
            return sorted(self._installing)

    def state(self, model_id: str) -> str:
        if model_id in self._installing:
            return "installing"
        if self.is_installed(model_id):
            return "installed"
        p = self.partial_dir(model_id)
        if p.is_dir() and any(p.rglob("*")):
            return "partial"
        return "not_installed"

    def list(self) -> list[dict]:
        """Registry entries (plus unknown installed packs) with state, disk_mb, active, installed_at."""
        active = self.active()
        out = []
        ids = [m["id"] for m in self._registry_data()["models"]]
        ids += [i for i in self.installed() if i not in ids]
        for mid in ids:
            e = self.entry(mid)
            st = self.state(mid)
            item = dict(e)
            item.update(state=st, active=mid == active, installed_at=None, partial_mb=0)
            if st == "installed":
                man = read_json(self.model_dir(mid) / MANIFEST, {}) or {}
                item["installed_at"] = man.get("installed_at")
                item["n_plants"] = man.get("n_plants", e.get("n_plants"))
                item["disk_mb"] = round(_dir_size(self.model_dir(mid)) / _MB)
            elif st in ("partial", "installing"):
                item["partial_mb"] = round(_dir_size(self.partial_dir(mid)) / _MB)
            if st != "installed":
                item["local"] = self.local_summary(mid)
            out.append(item)
        return out

    # ------------------------------------------------------------------------- verification
    def verify(self, model_id: str, deep: bool = False, job=None) -> dict:
        """Check an installed pack's files. deep=True also re-hashes the weights (slow)."""
        d = self.model_dir(model_id)
        problems: list[str] = []
        man = read_json(d / MANIFEST, None)
        if not isinstance(man, dict):
            return {"model_id": model_id, "ok": False, "problems": ["缺少 model.json"]}
        if man.get("id") != model_id:
            problems.append(f"model.json 的 id 是 {man.get('id')!r}")
        if not (d / CONFIG_FILE).is_file():
            problems.append("缺少 open_clip_config.json")
        files = {f.get("name"): f for f in man.get("files") or [] if isinstance(f, dict)}
        weights = man.get("weights") or next((f for f in WEIGHT_FILES if (d / f).is_file()), None)
        if not weights or not (d / weights).is_file():
            problems.append("缺少权重文件")
        else:
            spec = files.get(weights) or {}
            size = (d / weights).stat().st_size
            if spec.get("size") and size != spec["size"]:
                problems.append(f"权重文件大小不符（{size} ≠ {spec['size']}）")
            elif deep and spec.get("sha256"):
                if dl.sha256_file(d / weights, job) != str(spec["sha256"]).lower():
                    problems.append("权重文件校验失败（sha256 不符）")
        dim = int(man.get("dim") or 0)
        try:
            arr = np.load(d / TOL_NPY, mmap_mode="r")
            meta = read_json(d / TOL_JSON, {}) or {}
            names = meta.get("names") or []
            if arr.ndim != 2 or (dim and arr.shape[0] != dim):
                problems.append(f"ToL 嵌入形状 {list(arr.shape)} 与维度 {dim} 不符")
            elif arr.shape[1] != len(names):
                problems.append(f"ToL 嵌入列数 {arr.shape[1]} 与名称数 {len(names)} 不符")
            del arr
        except (OSError, ValueError) as exc:
            problems.append(f"ToL 文件无法读取：{exc}")
        return {"model_id": model_id, "ok": not problems, "problems": problems}

    # ------------------------------------------------------------------------- install / remove
    def _urls(self, kind: str, repo: str, revision: str, name: str) -> list[str]:
        templates = dict(DEFAULT_TEMPLATES, **(self._registry_data().get("url_templates") or {}))
        endpoints = self.config.get("network.hf_endpoints") or DEFAULT_ENDPOINTS
        tpl = templates[kind]
        return [tpl.format(endpoint=str(e).rstrip("/"), repo=repo, revision=revision, file=name)
                for e in endpoints if e]

    def _files(self, e: dict) -> list[dict]:
        """[{name, size, sha256, urls, dest_rel}] for every file of a registry entry."""
        out = []
        files = e.get("files") or [{"name": CONFIG_FILE}, {"name": e.get("weights") or WEIGHT_FILES[0]}]
        for f in files:
            out.append({"name": f["name"], "size": f.get("size"), "sha256": f.get("sha256"),
                        "urls": self._urls("model", e["repo"], e["revision"], f["name"]),
                        "dest": f["name"].rsplit("/", 1)[-1], "kind": "model", "repo": e["repo"]})
        tol = e.get("tol") or {}
        for key in ("npy", "json"):
            f = tol.get(key)
            if not isinstance(f, dict):
                raise PbiError(f"模型注册表缺少 {e['id']} 的 ToL 文件信息", code="INTERNAL")
            out.append({"name": f["name"], "size": f.get("size"), "sha256": f.get("sha256"),
                        "urls": self._urls("dataset", tol["repo"], tol["revision"], f["name"]),
                        "dest": f"{RAW}/{f['name'].rsplit('/', 1)[-1]}", "tol": key,
                        "kind": "dataset", "repo": tol["repo"]})
        return out

    def local_summary(self, model_id: str) -> dict | None:
        """What of this model is already on the computer (Hugging Face cache, scanned folders)."""
        try:
            e = self.entry(model_id)
            if not e.get("repo") or not e.get("revision"):
                return None
            return self.local.summary(self._files(e), model_id)
        except Exception:  # noqa: BLE001 - only a hint
            log.exception("local file lookup failed for %s", model_id)
            return None

    def scan_local(self, folder: str, job=None) -> dict:
        """Search a folder for model files / packs of every registry model (see localfiles)."""
        folder = str(folder or "").strip().strip('"')
        if not folder or not os.path.isabs(folder) or not os.path.isdir(folder):
            raise BadInput(f"文件夹不存在：{folder}")
        entries = [e for e in self.registry() if e.get("repo") and e.get("revision")]
        return self.local.scan_folder(folder, entries, self._files, job)

    def install(self, model_id: str, job, keep_raw: bool = False) -> dict:
        e = self.entry(model_id)
        if not e.get("repo") or not e.get("revision"):
            raise BadInput(f"模型 {model_id} 不能从网上安装（注册表里没有下载信息）")
        with self._lock:
            if model_id in self._installing:
                raise Conflict(f"模型 {model_id} 正在安装")
            self._installing.add(model_id)
        try:
            return self._install(e, job, keep_raw)
        finally:
            with self._lock:
                self._installing.discard(model_id)

    def _install(self, e: dict, job, keep_raw: bool) -> dict:
        mid = e["id"]
        job = job or _NullJob()
        if hasattr(job, "plan"):
            job.plan(INSTALL_STAGES)
        part = self.partial_dir(mid)
        part.mkdir(parents=True, exist_ok=True)
        files = self._files(e)

        pack = self.local.pack(mid)
        if pack is not None:       # a complete model pack found by a folder scan: link / copy it
            job.stage("download", "从本机复制模型包", total=None)

            def rep(done, total):
                job.progress(done=round(done / _MB), total=max(1, round(total / _MB)),
                             message=f"从本机复制模型包：{done / _MB:.0f}/{total / _MB:.0f} MB")
            shutil.rmtree(part, ignore_errors=True)
            copy_pack(pack, part, job, rep)
            man = read_json(part / MANIFEST, {}) or {}
            res = {"n_plants": int(man.get("n_plants") or e.get("n_plants") or 0),
                   "dim": int(man.get("dim") or e.get("dim") or 0)}
            log.info("model %s imported from the pack %s", mid, pack)
            return self._finish(e, part, res, job, keep_raw=False, how="import")

        # files already on this computer (Hugging Face cache, scanned folders) are reused
        hits: dict[str, tuple[Path, str]] = {}
        for f in files:
            if not (part / f["dest"]).is_file():
                hit = self.local.find(f, f["kind"], f["repo"])
                if hit:
                    hits[f["name"]] = hit
        linkable = sum(int(f["size"] or 0) for f in files if f["name"] in hits
                       and os.path.splitdrive(str(hits[f["name"]][0]))[0].lower() == os.path.splitdrive(str(part))[0].lower())

        # disk check for the whole install (downloads + subset), minus what is already there
        have = _dir_size(part)
        need = int(float(e.get("install_peak_mb") or 0) * _MB) - have - linkable
        free = shutil.disk_usage(part).free
        if need > 0 and free < need:
            raise PbiError(f"磁盘空间不足：安装 {e.get('title') or mid} 还需要约 {need / 2**30:.1f} GB，"
                           f"剩余 {free / 2**30:.1f} GB（可以在设置里把模型目录改到其他磁盘）",
                           code="DISK_FULL", detail=str(self.models_dir))

        total = sum(int(f["size"] or 0) for f in files)
        job.stage("download", "下载模型文件" if not hits else "准备模型文件（本机已有的直接复用）",
                  total=max(1, round(total / _MB)) if total else None)
        session = self.session_factory() if self.session_factory else None
        base = 0
        reused = 0
        try:
            for f in files:
                job.check()
                dest = part / f["dest"]
                label = f["name"].rsplit("/", 1)[-1]
                if f["name"] in hits and not dest.is_file():
                    src, where = hits[f["name"]]
                    place = "Hugging Face 缓存" if where == "hf" else "本机文件夹"

                    def copied(done, size, base=base, label=label, place=place):
                        job.progress(done=round((base + done) / _MB),
                                     message=f"从{place}复制 {label}：{done / _MB:.0f}/{(size or 0) / _MB:.0f} MB")
                    job.progress(done=round(base / _MB), message=f"复用{place}里的 {label}，校验中…")
                    try:
                        link_or_copy(src, dest, job, copied)
                        reused += 1
                    except OSError as exc:
                        job.warn(f"无法复用本机的 {label}（{exc.strerror or exc}），改为下载")
                verb = "校验本机文件" if dest.is_file() else "下载"

                def report(done, _size, base=base, label=label, verb=verb):
                    msg = f"{verb} {label}：{done / _MB:.0f}" + (f"/{_size / _MB:.0f}" if _size else "") + " MB"
                    job.progress(done=round((base + done) / _MB), message=msg)

                # verifies the sha256 of a reused file too, and downloads it when it does not match
                dl.download(f["urls"], dest, size=f["size"], sha256=f["sha256"], job=job, session=session,
                            progress=report, label=label)
                base += int(f["size"] or dest.stat().st_size)
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:  # noqa: BLE001
                    pass
        if reused:
            log.info("model %s: %d of %d files reused from this computer", mid, reused, len(files))

        npy = next(part / f["dest"] for f in files if f.get("tol") == "npy")
        names_json = next(part / f["dest"] for f in files if f.get("tol") == "json")
        tol = e.get("tol") or {}
        job.stage("subset", "切出植物子集", total=int(e.get("dim") or 0) or None)
        res = build_plant_subset(npy, names_json, part, job, source_file=tol.get("npy", {}).get("name", ""),
                                 source_sha256=tol.get("npy", {}).get("sha256", ""),
                                 extra={"source_repo": tol.get("repo", ""), "source_revision": tol.get("revision", "")})
        if e.get("dim") and res["dim"] != int(e["dim"]):
            raise PbiError("ToL 嵌入维度与模型不符", code="MODEL_MISMATCH", detail=f"{res['dim']} != {e['dim']}")
        if e.get("n_plants") and res["n_plants"] != int(e["n_plants"]):
            job.warn(f"植物数量 {res['n_plants']} 与注册表记录的 {e['n_plants']} 不同")
        return self._finish(e, part, res, job, keep_raw=keep_raw, how="app")

    def _finish(self, e: dict, part: Path, res: dict, job, keep_raw: bool, how: str) -> dict:
        """Write model.json, swap the partial folder into place, keep the active model, self-test."""
        mid = e["id"]
        job.stage("finish", "写入模型包", total=1)
        job.check()
        target = self.model_dir(mid)
        raw = part / RAW
        if keep_raw:
            log.info("keeping raw ToL files of %s", mid)
        else:
            shutil.rmtree(raw, ignore_errors=True)
        manifest = dict(e)
        manifest.update(n_plants=res["n_plants"], installed_at=now_iso(), app_version=__version__,
                        installed_by=how)
        write_json(part / MANIFEST, manifest)     # atomic replace: a hard-linked source is never touched
        prev_active = self.active()
        if target.exists():
            _rmtree(target)
            if target.exists():
                raise PbiError(f"旧的模型文件夹无法替换（可能正被占用）：{target}", code="CONFLICT", status=409)
        try:
            os.replace(part, target)
        except OSError as exc:
            raise PbiError(f"无法把模型移到 {target}：{exc}", code="INTERNAL", detail=str(exc)) from None
        job.progress(1, message=f"{e.get('title') or mid} 已安装")
        log.info("model %s installed (%d plants)", mid, res["n_plants"])

        # the first installed model becomes active; otherwise the model in use stays active
        # (also when it was only the implicit fallback, so installing never switches models)
        if prev_active is None or not self.is_installed(prev_active):
            self.activate(mid)
        elif self.config.get("bioclip.active_model") != prev_active:
            self.activate(prev_active)

        self_test = None
        if self.verifier is not None:
            job.stage("verify", "加载模型自检", total=1)
            try:
                self_test = self.verifier(mid, job)
                job.progress(1, message=f"自检通过：{self_test.get('device', '')}")
            except PbiError as exc:
                if exc.code == "CANCELLED":
                    raise
                if exc.code == "WORKER_NOT_INSTALLED":
                    job.warn("模型已安装；BioCLIP 运行环境还没准备好，跳过了加载自检")
                    self_test = {"ok": None, "code": exc.code, "message": exc.message}
                else:
                    job.warn(f"模型已安装，但自检没有通过：{exc.message}")
                    self_test = {"ok": False, "code": exc.code, "message": exc.message}
        return {"model_id": mid, "n_plants": res["n_plants"], "dim": res["dim"],
                "disk_mb": round(_dir_size(target) / _MB), "installed_at": manifest["installed_at"],
                "self_test": self_test}

    def remove(self, model_id: str) -> None:
        self._check_id(model_id)
        with self._lock:
            if model_id in self._installing:
                raise Conflict(f"模型 {model_id} 正在安装，不能删除")
        target, part = self.model_dir(model_id), self.partial_dir(model_id)
        if not target.exists() and not part.exists():
            raise NotFound(f"模型 {model_id} 没有安装")
        _rmtree(target)
        _rmtree(part)
        if target.exists():
            raise PbiError(f"模型文件夹删不掉（可能正被占用）：{target}", code="CONFLICT", status=409)
        if self.config.get("bioclip.active_model") == model_id:
            others = self.installed()
            self.config.update({"bioclip": {"active_model": others[0] if others else None}})
        log.info("model %s removed", model_id)


class _NullJob:
    def stage(self, *a, **k): pass
    def progress(self, *a, **k): pass
    def warn(self, msg): log.warning("%s", msg)
    def check(self): pass
