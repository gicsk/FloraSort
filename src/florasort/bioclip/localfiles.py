"""Model files that are already on this computer, so installing a model can skip the download.

Two places are searched:
  * the Hugging Face cache (HF_HUB_CACHE / HF_HOME / ~/.cache/huggingface/hub). Large files there are
    stored as blobs named by their sha256, which the registry pins, so a match is exact; small files
    (open_clip_config.json) are found in the repo's snapshots by name and checked by sha256;
  * folders the user points at ("在文件夹中查找…"): files whose size matches a registry file are
    hashed, and whole FloraSort model packs (a folder with model.json) are recognised too.
    Results are remembered in <models>/local_sources.json.

Files are hard-linked into the install folder when they are on the same volume (no extra disk
space, the original is never modified) and copied otherwise; download.download() then verifies the
sha256 as for a downloaded file.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from ..errors import Cancelled
from ..fsutil import now_iso, read_json, write_json
from . import download as dl

log = logging.getLogger(__name__)

SOURCES_JSON = "local_sources.json"
SCAN_MAX_DEPTH = 7
SCAN_SKIP = {"$recycle.bin", "system volume information", "windows", "program files", "program files (x86)",
             "programdata", "node_modules", ".git", "__pycache__", "site-packages", ".trash"}
SMALL_FILE = 4 * 1024 * 1024          # files below this are hashed when found by name
_MB = 1024 * 1024
PACK_FILES = ("model.json", "open_clip_config.json", "tol_plants_f16.npy", "tol_plants.json")


def hf_hub_dirs() -> list[Path]:
    """Existing Hugging Face hub cache folders, most specific first."""
    cands: list[Path] = []
    for env in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(env):
            cands.append(Path(os.environ[env]))
    if os.environ.get("HF_HOME"):
        cands.append(Path(os.environ["HF_HOME"]) / "hub")
    if os.environ.get("XDG_CACHE_HOME"):
        cands.append(Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub")
    cands.append(Path.home() / ".cache" / "huggingface" / "hub")
    out, seen = [], set()
    for c in cands:
        key = os.path.normcase(str(c))
        if key not in seen and c.is_dir():
            seen.add(key)
            out.append(c)
    return out


def repo_folder(kind: str, repo: str) -> str:
    return f"{'datasets' if kind == 'dataset' else 'models'}--{repo.replace('/', '--')}"


def _size(p: Path) -> int | None:
    try:
        return p.stat().st_size
    except OSError:
        return None


def link_or_copy(src: Path, dest: Path, job=None, progress=None) -> str:
    """Hard-link src to dest (same volume) or copy it; returns "link" or "copy". Never touches src."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = Path(os.path.realpath(src))
    try:
        os.link(src, dest)
        return "link"
    except OSError:
        pass
    tmp = dest.with_name(dest.name + ".copy")
    total = _size(src) or 0
    done = 0
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            while block := fi.read(8 * _MB):
                fo.write(block)
                done += len(block)
                if job is not None:
                    job.check()
                if progress is not None:
                    progress(done, total)
        os.replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return "copy"


class LocalFiles:
    """Finds registry files (and whole model packs) that already exist on this computer."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.path = self.models_dir / SOURCES_JSON

    # ------------------------------------------------------------------------- memory
    def _load(self) -> dict:
        data = read_json(self.path, None)
        if not isinstance(data, dict):
            data = {}
        files = data.get("files") if isinstance(data.get("files"), dict) else {}
        packs = data.get("packs") if isinstance(data.get("packs"), dict) else {}
        folders = [f for f in data.get("folders") or [] if isinstance(f, str)]
        return {"files": files, "packs": packs, "folders": folders}

    def _save(self, data: dict) -> None:
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.path, data)
        except OSError:
            log.warning("cannot write %s", self.path)

    # ------------------------------------------------------------------------- lookups
    def find(self, f: dict, kind: str, repo: str) -> tuple[Path, str] | None:
        """(path, where) of a file matching the registry spec f ({name, size, sha256}), else None.
        where is "hf" (Hugging Face cache) or "folder" (found by a folder scan)."""
        size, sha = f.get("size"), str(f.get("sha256") or "").lower()
        if not size or not sha:
            return None
        rem = self._load()["files"].get(sha)
        if isinstance(rem, str) and _size(Path(rem)) == size:
            return Path(rem), "folder"
        hubs = hf_hub_dirs()
        for hub in hubs:                       # LFS blobs are named by their sha256
            try:
                repos = [d for d in hub.iterdir() if d.name.startswith(("models--", "datasets--"))]
            except OSError:
                continue
            for rd in repos:
                blob = rd / "blobs" / sha
                if _size(blob) == size:
                    return blob, "hf"
        if size <= SMALL_FILE:                 # small git files: by name in the repo's snapshots
            name = f.get("name") or ""
            for hub in hubs:
                snaps = hub / repo_folder(kind, repo) / "snapshots"
                try:
                    revs = list(snaps.iterdir())
                except OSError:
                    continue
                for rev in revs:
                    cand = rev / name
                    if _size(cand) == size:
                        try:
                            if dl.sha256_file(cand) == sha:
                                return Path(os.path.realpath(cand)), "hf"
                        except OSError:
                            continue
        return None

    def pack(self, model_id: str) -> Path | None:
        """A complete FloraSort model pack for model_id remembered from a folder scan."""
        p = self._load()["packs"].get(model_id)
        if isinstance(p, str) and _is_pack(Path(p), model_id):
            return Path(p)
        return None

    def summary(self, files: list[dict], model_id: str) -> dict:
        """{"found","total","found_mb","missing_mb","pack","sources"} for one model's files
        (files: ModelManager._files() items, which carry kind/repo)."""
        pack = self.pack(model_id)
        if pack is not None:
            # same drive as the models folder -> installed by hard links (instant, no extra space)
            same = os.path.splitdrive(str(pack))[0].lower() == os.path.splitdrive(str(self.models_dir.resolve()))[0].lower()
            return {"found": len(files), "total": len(files), "found_mb": 0, "missing_mb": 0, "pack": True,
                    "sources": ["模型包"], "path": str(pack), "same_drive": same}
        found = 0
        found_b = missing_b = 0
        sources: list[str] = []
        for f in files:
            hit = self.find(f, f.get("kind", "model"), f.get("repo", ""))
            if hit:
                found += 1
                found_b += int(f.get("size") or 0)
                label = "Hugging Face 缓存" if hit[1] == "hf" else "本机文件夹"
                if label not in sources:
                    sources.append(label)
            else:
                missing_b += int(f.get("size") or 0)
        return {"found": found, "total": len(files), "found_mb": round(found_b / _MB),
                "missing_mb": round(missing_b / _MB), "pack": False, "sources": sources}

    # ------------------------------------------------------------------------- folder scan
    def scan_folder(self, folder: str, registry: list[dict], files_of, job=None) -> dict:
        """Search `folder` for registry files (by size, then sha256) and model packs; remember them.
        files_of(entry) -> that entry's file specs. Returns {"found_files","packs","models":{id:summary}}."""
        root = Path(folder)
        by_size: dict[int, list[str]] = {}
        for e in registry:
            for f in files_of(e):
                if f.get("size") and f.get("sha256"):
                    by_size.setdefault(int(f["size"]), []).append(str(f["sha256"]).lower())
        ids = {e["id"] for e in registry}
        data = self._load()
        if job is not None and hasattr(job, "stage"):
            job.stage("scan", "查找文件", total=None)
        cands: list[Path] = []
        packs: dict[str, str] = {}
        n_dirs = 0
        t0 = time.monotonic()
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            if job is not None:
                job.check()
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            n_dirs += 1
            names = {e.name for e in entries}
            if "model.json" in names:
                man = read_json(d / "model.json", None)
                mid = man.get("id") if isinstance(man, dict) else None
                if mid in ids and _is_pack(d, mid):
                    packs[mid] = str(d)
                    continue
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if depth < SCAN_MAX_DEPTH and e.name.lower() not in SCAN_SKIP and not e.name.startswith("$"):
                            stack.append((Path(e.path), depth + 1))
                    elif e.is_file(follow_symlinks=False) and e.stat().st_size in by_size:
                        cands.append(Path(e.path))
                except OSError:
                    continue
            if job is not None and n_dirs % 50 == 0:
                job.progress(done=n_dirs, message=f"已查看 {n_dirs} 个文件夹，找到 {len(cands)} 个大小相符的文件")
        log.info("local model scan of %s: %d dirs, %d candidates, %d packs (%.1f s)",
                 root, n_dirs, len(cands), len(packs), time.monotonic() - t0)
        found = 0
        if job is not None and hasattr(job, "stage"):
            job.stage("verify", "校验文件", total=len(cands) or None)
        for i, p in enumerate(cands):
            if job is not None:
                job.progress(done=i, message=f"校验 {p.name}")
            try:
                digest = dl.sha256_file(p, job)
            except Cancelled:
                raise
            except OSError:
                continue
            if digest in by_size.get(_size(p) or -1, []):
                data["files"][digest] = str(p)
                found += 1
        data["packs"].update(packs)
        key = os.path.normcase(str(root))
        if key not in {os.path.normcase(x) for x in data["folders"]}:
            data["folders"].append(str(root))
        data["updated"] = now_iso()
        self._save(data)
        models = {e["id"]: self.summary(files_of(e), e["id"]) for e in registry}
        return {"folder": str(root), "found_files": found, "packs": sorted(packs), "dirs": n_dirs, "models": models}


def _is_pack(d: Path, model_id: str) -> bool:
    if not all((d / f).is_file() for f in PACK_FILES):
        return False
    man = read_json(d / "model.json", None)
    if not isinstance(man, dict) or man.get("id") != model_id:
        return False
    from .models import WEIGHT_FILES
    return any((d / w).is_file() for w in WEIGHT_FILES)


def copy_pack(src: Path, dest: Path, job=None, progress=None) -> None:
    """Link or copy the top-level files of a model pack into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    files = [p for p in Path(src).iterdir() if p.is_file()]
    total = sum(_size(p) or 0 for p in files)
    base = 0
    for p in files:
        target = dest / p.name
        if target.exists():
            target.unlink()

        def rep(done, _size_, base=base):
            if progress is not None:
                progress(base + done, total)
        link_or_copy(p, target, job, rep)
        base += _size(p) or 0
        if progress is not None:
            progress(base, total)
