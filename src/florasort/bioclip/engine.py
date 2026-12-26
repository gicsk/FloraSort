"""BioclipEngine: the main-process facade over the worker (SPEC 5.4 / 8.3).

Used by the pipeline, the library ("compute features") and layers. Everything numeric that is not
an image/text encoder runs here in numpy; the worker only encodes and ranks on the ToL.

* embed(): EmbedCache (emb_<model>.sqlite, key = photo fingerprint) first; the rest goes to the
  worker 64 at a time (HEIC converted to JPEG first), each chunk is cached at once and
  job.check() runs between chunks. Progress is reported as increments (job.progress(inc=...)),
  so callers own the stage and its total.
* rank_tol(): worker top-k over the plant ToL, indices mapped to names via TolIndex; also log_z.
* label_matrix(): [D, n] label embeddings for checklist / library species: the ToL row of the
  name (or of its alias, e.g. the accepted name), else a text embedding cached as "txt:<name>".
* The model is pinned by ensure_loaded(): later calls keep using it even if another model is
  activated meanwhile; the next ensure_loaded() switches. The worker stops after
  config.bioclip.idle_unload_min minutes without calls and comes back on the next call.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..cache import EmbedCache
from ..errors import PbiError
from ..paths import long_path, resource, worker_script
from .client import WorkerClient, WorkerError, decode_array, encode_array
from .tol import TolIndex

log = logging.getLogger(__name__)

EMBED_CHUNK = 64            # paths per embed_images request (worker limit)
TEXT_CHUNK = 32             # names per text_embed request (worker limit)
ROWS_CHUNK = 4096           # ToL rows per tol_rows request
RANK_CHUNK = 256            # queries per rank_tol request
START_TIMEOUT = 120.0
LOAD_TIMEOUT = 900.0
EMBED_TIMEOUT = 600.0       # max silence while embedding (progress events reset it)
CALL_TIMEOUT = 300.0
DEFAULT_LOGIT_SCALE = 100.0


class BioclipEngine:
    def __init__(self, models, runtime, paths, config, *, client_factory: Callable[..., Any] | None = None,
                 script: Path | None = None):
        self.models = models
        self.runtime = runtime
        self.paths = paths
        self.config = config
        self._client_factory = client_factory or WorkerClient
        self._script = Path(script) if script else None
        self._lock = threading.RLock()
        self._client: WorkerClient | None = None
        self._loaded: dict | None = None        # load result + model_id / model_dir / key
        self._pinned: str | None = None
        self._tol: TolIndex | None = None
        self._tol_dir: str | None = None
        self._caches: dict[str, EmbedCache] = {}
        self._state = "stopped"
        self._error = ""
        self._not_installed: tuple[str, str] | None = None   # (python, reason): worker cannot run there
        self._hello: dict | None = None
        try:
            if models is not None and hasattr(models, "verifier"):
                models.verifier = self.self_test
        except Exception:  # noqa: BLE001 - a placeholder ModelManager
            pass

    # ------------------------------------------------------------------------- properties
    def _active(self) -> str | None:
        try:
            return self.models.active()
        except Exception:  # noqa: BLE001
            return None

    @property
    def model_id(self) -> str | None:
        """The pinned (loaded) model, else the active one."""
        return self._pinned or self._active()

    @property
    def dim(self) -> int:
        if self._loaded:
            return int(self._loaded.get("dim") or 0)
        mid = self.model_id
        if not mid:
            return 0
        try:
            return int(self.models.manifest(mid).get("dim") or 0)
        except Exception:  # noqa: BLE001
            return 0

    @property
    def logit_scale(self) -> float:
        if self._loaded and self._loaded.get("logit_scale"):
            return float(self._loaded["logit_scale"])
        return DEFAULT_LOGIT_SCALE

    @property
    def busy(self) -> bool:
        c = self._client
        return bool(c is not None and c.busy)

    def worker_script(self) -> Path:
        if self._script:
            return self._script
        override = os.environ.get("PBI_WORKER_SCRIPT", "").strip()
        return Path(override) if override else worker_script()

    # ------------------------------------------------------------------------- availability
    def available(self) -> tuple[bool, str]:
        if not self.config.get("bioclip.enabled", True):
            return False, "本地 BioCLIP 已在设置里关闭"
        mid = self._active()
        if not mid:
            try:
                none = not self.models.installed()
            except Exception:  # noqa: BLE001
                none = True
            return False, ("还没有安装本地 BioCLIP 模型（在“本地模型”页下载）" if none
                           else "还没有选择要使用的本地模型（在“本地模型”页设为当前）")
        try:
            exe, _src = self.runtime.python_exe()
        except Exception:  # noqa: BLE001
            exe = None
        if exe is None:
            if getattr(self.runtime, "installing", False):
                return False, "BioCLIP 运行环境正在安装"
            return False, "还没有安装 BioCLIP 运行环境（在“本地模型”页安装，或指定已有的 Python）"
        if not Path(exe).is_file():
            return False, f"找不到 BioCLIP 运行环境的 Python：{exe}"
        if not self.worker_script().is_file():
            return False, "程序缺少 BioCLIP worker 脚本（安装包不完整）"
        if self._not_installed and self._not_installed[0] == str(exe):
            return False, self._not_installed[1]
        return True, ""

    # ------------------------------------------------------------------------- worker / model
    def _idle_s(self) -> float | None:
        minutes = float(self.config.get("bioclip.idle_unload_min", 10) or 0)
        return minutes * 60 if minutes > 0 else None

    def apply_idle(self) -> None:
        """The idle time was changed in the settings: it counts for a running worker too."""
        client = self._client
        if client is not None:
            client.set_idle(self._idle_s())

    def _on_idle(self) -> None:
        self._loaded = None
        self._state = "stopped"
        self._tol = self._tol_dir = None        # ~70 MB of names in this process; read again when needed
        log.info("BioCLIP worker unloaded after being idle")

    def _get_client(self) -> WorkerClient:
        exe, _src = self.runtime.python_exe()
        if exe is None:
            raise PbiError("还没有安装 BioCLIP 运行环境", code="WORKER_NOT_INSTALLED")
        exe = Path(exe)
        if self._client is not None and Path(self._client.python_exe) != exe:
            log.info("worker python changed -> restarting the worker")
            self._client.stop()
            self._client, self._loaded = None, None
        if self._client is None:
            self._client = self._client_factory(exe, self.worker_script(), self.paths.logs / "worker.log",
                                                self.paths.tmp, idle_s=self._idle_s())
            self._client.on_idle = self._on_idle
        else:
            self.apply_idle()
        if not self._client.alive():
            self._state, self._error = "starting", ""
            self._loaded = None
            try:
                self._hello = self._client.start(timeout=START_TIMEOUT)
            except WorkerError as exc:
                self._state, self._error = "error", exc.message
                if exc.code == "WORKER_NOT_INSTALLED":
                    self._not_installed = (str(exe), exc.message)
                try:
                    self.runtime.mark_error(exe, exc.message)
                except Exception:  # noqa: BLE001
                    pass
                raise
            self._not_installed = None
            try:
                self.runtime.mark_ok(exe, self._hello)
            except Exception:  # noqa: BLE001
                pass
            self._state = "ready"
        return self._client

    def _load_args(self, mid: str) -> tuple[dict, dict]:
        manifest = self.models.manifest(mid)
        model_dir = Path(self.models.model_dir(mid)).resolve()
        args = {"model_dir": str(model_dir), "device": self.config.get("bioclip.device", "auto") or "auto",
                "precision": self.config.get("bioclip.precision", "fp16") or "fp16",
                "preprocess": manifest.get("preprocess") or "tol_resize"}
        return args, manifest

    def _load(self, mid: str, job=None) -> dict:
        """Start the worker if needed and load `mid` (no-op when it is already loaded)."""
        if job is not None:
            job.check()
        args, manifest = self._load_args(mid)
        client = self._get_client()
        key = (str(client.python_exe), tuple(sorted(args.items())))
        if self._loaded and self._loaded.get("key") == key and client.alive() and client.load_result:
            self._pinned = mid
            return self._public(self._loaded)
        if job is not None:
            job.progress(message=f"正在加载 {manifest.get('short_title') or manifest.get('title') or mid}…")
        self._state = "starting"
        t0 = time.monotonic()
        try:
            res = client.call("load", args, timeout=LOAD_TIMEOUT)
        except WorkerError as exc:
            self._state, self._error = ("error" if not client.alive() else "ready"), exc.message
            raise
        tol = self._tol_index(mid)
        dim = int(manifest.get("dim") or res.get("dim") or 0)
        if int(res.get("dim") or 0) != dim:
            raise PbiError("模型维度与 model.json 不符", code="MODEL_MISMATCH", detail=f"{res.get('dim')} != {dim}")
        if int(res.get("n_tol") or 0) != len(tol):
            raise PbiError("ToL 植物嵌入与名称数量不符（模型包可能已损坏，请重新安装）", code="MODEL_MISMATCH",
                           detail=f"n_tol={res.get('n_tol')} names={len(tol)}")
        self._loaded = dict(res, model_id=mid, model_dir=args["model_dir"], key=key,
                            wall_load_s=round(time.monotonic() - t0, 2))
        self._pinned = mid
        self._state, self._error = "ready", ""
        log.info("BioCLIP model %s loaded on %s in %.1fs", mid, res.get("device"), time.monotonic() - t0)
        if job is not None:
            for w in res.get("warnings") or []:
                job.warn(str(w))
        return self._public(self._loaded)

    @staticmethod
    def _public(loaded: dict) -> dict:
        return {k: v for k, v in loaded.items() if k != "key"}

    def ensure_loaded(self, job=None) -> dict:
        """Start the worker and load the active model (reloading when the model changed)."""
        with self._lock:
            ok, reason = self.available()
            if not ok:
                code = "MODEL_NOT_INSTALLED" if not self._active() else "WORKER_NOT_INSTALLED"
                raise PbiError(reason, code=code)
            return self._load(self._active(), job)

    def _ready(self, job=None) -> WorkerClient:
        """The worker with the pinned model loaded (restarted / reloaded when needed)."""
        mid = self._pinned or self._active()
        if not mid:
            raise PbiError("还没有安装本地 BioCLIP 模型", code="MODEL_NOT_INSTALLED")
        c = self._client
        if not (self._loaded and self._loaded.get("model_id") == mid and c is not None and c.alive()
                and c.load_result):
            self._load(mid, job)
        return self._client

    def _tol_index(self, mid: str) -> TolIndex:
        d = str(Path(self.models.model_dir(mid)).resolve())
        if self._tol is None or self._tol_dir != d:
            self._tol, self._tol_dir = TolIndex(Path(d)), d
        return self._tol

    def tol_index(self) -> TolIndex:
        mid = self.model_id
        if not mid:
            raise PbiError("还没有安装本地 BioCLIP 模型", code="MODEL_NOT_INSTALLED")
        with self._lock:
            return self._tol_index(mid)

    def tol_names(self) -> list[str]:
        return self.tol_index().names

    def emb_cache(self) -> EmbedCache:
        mid = self.model_id
        if not mid:
            raise PbiError("还没有安装本地 BioCLIP 模型", code="MODEL_NOT_INSTALLED")
        with self._lock:
            cache = self._caches.get(mid)
            if cache is None:
                dim = self.dim if (self._loaded and self._loaded.get("model_id") == mid) else None
                if dim is None:
                    try:
                        dim = int(self.models.manifest(mid).get("dim") or 0) or None
                    except Exception:  # noqa: BLE001
                        dim = None
                cache = self._caches[mid] = EmbedCache(self.paths.cache, mid, dim=dim)
            return cache

    # ------------------------------------------------------------------------- images
    def has_all(self, fps: list[str]) -> bool:
        """embed() of these photos with the active model would need no worker."""
        with self._lock:
            if not self._active() or self.model_id != self._active():       # another one is still loaded
                return False
            return self.emb_cache().known(fps) >= set(fps)

    def embed(self, paths: list[str], fps: list[str], job=None) -> tuple[np.ndarray, np.ndarray]:
        """(float32 [n, D], ok bool [n]) for these photos; failed rows are zero."""
        paths = [str(p) for p in paths]
        fps = list(fps) if fps is not None else [""] * len(paths)
        if len(fps) != len(paths):
            raise ValueError("paths and fps differ in length")
        n = len(paths)
        with self._lock:
            if not self.model_id:
                raise PbiError("还没有安装本地 BioCLIP 模型", code="MODEL_NOT_INSTALLED")
            dim = self.dim
            out = np.zeros((n, dim), dtype=np.float32)
            ok = np.zeros(n, dtype=bool)
            if not n:
                return out, ok
            cache = self.emb_cache()
            keyed = [i for i in range(n) if fps[i]]
            if keyed and dim:
                vecs, found = cache.get_many([fps[i] for i in keyed])
                for j, i in enumerate(keyed):
                    if found[j]:
                        out[i], ok[i] = vecs[j], True
            # one worker row per distinct photo still missing
            groups: dict[str, list[int]] = {}
            for i in range(n):
                if not ok[i]:
                    groups.setdefault(fps[i] or f"path:{paths[i]}", []).append(i)
            todo = [rows[0] for rows in groups.values()]
            if job is not None:
                job.progress(inc=n - sum(len(r) for r in groups.values()))
            if not todo:
                return out, ok           # everything cached: no need to start the worker
            client = self._ready(job)
            if self.dim != dim:          # manifest without "dim": take the loaded model's
                dim = self.dim
                out = np.zeros((n, dim), dtype=np.float32)
            bs = int(self.config.get("bioclip.batch_size", 16) or 16)
            for start in range(0, len(todo), EMBED_CHUNK):
                if job is not None:
                    job.check()
                chunk = todo[start:start + EMBED_CHUNK]
                wpaths, sent = [], []
                for i in chunk:
                    try:
                        wpaths.append(self._worker_path(paths[i], fps[i]))
                        sent.append(i)
                    except Exception as exc:  # noqa: BLE001 - unreadable HEIC etc.
                        log.warning("cannot prepare %s for BioCLIP: %s", paths[i], exc)
                        if job is not None:
                            job.progress(inc=len(groups[fps[i] or f"path:{paths[i]}"]))
                if not sent:
                    continue
                done_rows = {"n": 0}

                def on_progress(done: int, _total: int, sent=sent, done_rows=done_rows) -> None:
                    if job is None:
                        return
                    inc = 0
                    for k in range(done_rows["n"], min(done, len(sent))):
                        i = sent[k]
                        inc += len(groups[fps[i] or f"path:{paths[i]}"])
                    done_rows["n"] = max(done_rows["n"], min(done, len(sent)))
                    if inc:
                        job.progress(inc=inc)

                res = client.call("embed_images", {"paths": wpaths, "batch_size": bs}, timeout=EMBED_TIMEOUT,
                                  on_progress=on_progress)
                emb = decode_array(res["emb"])
                failed = {int(k) for k in res.get("failed") or []}
                errors = res.get("errors") or {}
                good_rows, good_keys = [], []
                for k, i in enumerate(sent):
                    if k in failed:
                        log.info("BioCLIP could not read %s: %s", paths[i], errors.get(str(k), ""))
                        continue
                    for r in groups[fps[i] or f"path:{paths[i]}"]:
                        out[r], ok[r] = emb[k], True
                    if fps[i]:
                        good_rows.append(k)
                        good_keys.append(fps[i])
                if good_keys:
                    cache.put_many(good_keys, emb[good_rows])
                if job is not None and done_rows["n"] < len(sent):
                    on_progress(len(sent), len(sent))
            return out, ok

    embed_paths = embed

    def _worker_path(self, path: str, fp: str) -> str:
        from .. import imaging
        if imaging.is_heic(path):
            imaging.register_heif()
            fp = fp or hashlib.sha1(os.path.normcase(path).encode("utf-8")).hexdigest()[:20]
            path = imaging.worker_path(path, fp, self.paths.heic)
        return long_path(os.path.abspath(path))

    # ------------------------------------------------------------------------- ToL / text
    def rank_tol(self, q: np.ndarray, k: int = 3) -> tuple[list[list[tuple[str, float]]], np.ndarray]:
        """Top-k ToL plants per (L2-normalized) query row and log_z [m] of each query."""
        q = np.asarray(q, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        with self._lock:
            client = self._ready()
            names = self._tol.names
            tops: list[list[tuple[str, float]]] = []
            log_z: list[float] = []
            for start in range(0, len(q), RANK_CHUNK):
                res = client.call("rank_tol", {"q": encode_array(q[start:start + RANK_CHUNK]), "k": int(k)},
                                  timeout=CALL_TIMEOUT)
                for idx_row, p_row in zip(res["idx"], res["prob"]):
                    tops.append([(names[int(i)], float(p)) for i, p in zip(idx_row, p_row)])
                log_z += [float(x) for x in res["log_z"]]
            return tops, np.asarray(log_z, dtype=np.float32)

    rank_open = rank_tol

    def tol_rows(self, idx: list[int]) -> np.ndarray:
        """ToL embeddings [len(idx), D] (float32 of the fp16 plant subset)."""
        with self._lock:
            client = self._ready()
            dim = self.dim
            out = np.zeros((len(idx), dim), dtype=np.float32)
            for start in range(0, len(idx), ROWS_CHUNK):
                part = [int(i) for i in idx[start:start + ROWS_CHUNK]]
                res = client.call("tol_rows", {"idx": part}, timeout=CALL_TIMEOUT)
                out[start:start + len(part)] = decode_array(res["rows"])
            return out

    def text_embed(self, names: list[str], job=None) -> np.ndarray:
        """Template-averaged text embeddings [n, D], cached as "txt:<name>"."""
        names = [str(n) for n in names]
        with self._lock:
            client = self._ready(job)
            dim = self.dim
            out = np.zeros((len(names), dim), dtype=np.float32)
            if not names:
                return out
            cache = self.emb_cache()
            vecs, found = cache.get_many(["txt:" + n for n in names])
            if found.any():
                out[found] = vecs[found]
            missing = list(dict.fromkeys(n for n, f in zip(names, found) if not f))
            got: dict[str, np.ndarray] = {}
            for start in range(0, len(missing), TEXT_CHUNK):
                if job is not None:
                    job.check()
                part = missing[start:start + TEXT_CHUNK]
                res = client.call("text_embed", {"names": part}, timeout=CALL_TIMEOUT)
                emb = decode_array(res["emb"])
                cache.put_many(["txt:" + n for n in part], emb)
                got.update(zip(part, emb))
                if job is not None:
                    job.progress(inc=len(part))
            for i, n in enumerate(names):
                if not found[i]:
                    out[i] = got[n]
            return out

    def label_matrix(self, names: list[str], aliases: dict | None = None, job=None) -> tuple[np.ndarray, list[str]]:
        """([D, n] label embeddings, names that had to be text-encoded)."""
        names = [str(n) for n in names]
        with self._lock:
            self._ready(job)
            dim = self.dim
            E = np.zeros((len(names), dim), dtype=np.float32)
            if not names:
                return E.T.copy(), []
            pos = self._tol.positions(names, aliases or {})
            hit = [i for i, p in enumerate(pos) if p >= 0]
            if hit:
                E[hit] = self.tol_rows([pos[i] for i in hit])
            missing = [i for i, p in enumerate(pos) if p < 0]
            if missing:
                E[missing] = self.text_embed([names[i] for i in missing], job)
            return np.ascontiguousarray(E.T), [names[i] for i in missing]

    label_embeddings = label_matrix

    # ------------------------------------------------------------------------- self test
    def self_test(self, model_id: str | None = None, job=None) -> dict:
        """Load `model_id` (default: active), encode the bundled sample photo and rank it.
        {"model_id","device","device_name","load_s","img_s","top1","top1_p"}. Afterwards the
        previously pinned model is restored lazily (next call reloads it if different)."""
        with self._lock:
            ok, reason = self.available()
            mid = model_id or self._active()
            if not mid:
                raise PbiError(reason or "还没有安装本地 BioCLIP 模型", code="MODEL_NOT_INSTALLED")
            if not ok and self.config.get("bioclip.enabled", True) and self._active():
                raise PbiError(reason, code="WORKER_NOT_INSTALLED")
            previous = self._pinned
            t0 = time.monotonic()
            info = self._load(mid, job)
            load_s = round(time.monotonic() - t0, 2)
            sample = self._sample_image()
            t1 = time.monotonic()
            res = self._client.call("embed_images", {"paths": [str(sample)]}, timeout=EMBED_TIMEOUT)
            img_s = round(time.monotonic() - t1, 3)
            if res.get("failed"):
                raise PbiError("自检失败：样图无法编码", code="INTERNAL", detail=str(res.get("errors")))
            emb = decode_array(res["emb"])
            tops, _ = self.rank_tol(emb, k=1)
            top = tops[0][0] if tops and tops[0] else ("", 0.0)
            if previous and previous != mid:
                self._pinned = previous
            return {"model_id": mid, "device": info.get("device"), "device_name": info.get("device_name"),
                    "precision": info.get("precision"), "load_s": info.get("load_s", load_s), "wall_load_s": load_s,
                    "img_s": img_s, "top1": top[0], "top1_p": round(float(top[1]), 4), "n_tol": info.get("n_tol")}

    def runtime_test(self, job=None) -> dict:
        """POST /api/runtime/test: worker hello, then (when a model is installed) load it and
        encode the sample photo. {"python","torch","cuda","device","device_name","load_s",
        "img_s","top1",...}; without a model only the hello part is filled in."""
        stages = [("hello", "启动 BioCLIP worker"), ("model", "加载模型并编码样图")]
        if job is not None and hasattr(job, "plan"):
            job.plan(stages)
        with self._lock:
            if job is not None:
                job.stage(*stages[0], total=1)
            exe, src = self.runtime.python_exe()
            if exe is None:
                raise PbiError("还没有安装 BioCLIP 运行环境（在“本地模型”页安装，或指定已有的 Python）",
                               code="WORKER_NOT_INSTALLED")
            t0 = time.monotonic()
            self._get_client()
            hello = dict(self._hello or {})
            out = {"python_exe": str(exe), "source": src, "python": hello.get("python"),
                   "torch": hello.get("torch"), "open_clip": hello.get("open_clip"), "cuda": hello.get("cuda"),
                   "device": "cuda" if hello.get("cuda") else "cpu", "device_name": hello.get("device_name"),
                   "vram_mb": hello.get("vram_mb"), "start_s": round(time.monotonic() - t0, 2),
                   "model_id": None, "load_s": None, "img_s": None, "top1": None, "top1_p": None}
            if job is not None:
                job.progress(1, message=f"worker 已启动：{out['device_name'] or out['device']}")
                job.stage(*stages[1], total=1)
            if not self._active():
                out["note"] = "还没有安装本地模型，只测试了运行环境"
                return out
            out.update(self.self_test(job=job))
            if job is not None:
                job.progress(1, message=f"自检完成：{out.get('top1') or ''}")
            return out

    def _sample_image(self) -> Path:
        p = resource("sample.jpg")
        if p.is_file():
            return p
        out = Path(self.paths.tmp) / "pbi_selftest.jpg"
        if not out.is_file():
            from PIL import Image
            out.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(7)
            arr = np.clip(rng.normal([70, 140, 60], 35, (224, 224, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr, "RGB").save(out, "JPEG", quality=90)
        return out

    # ------------------------------------------------------------------------- status / stop
    def status(self) -> dict:
        c = self._client
        alive = bool(c is not None and c.alive())
        if alive and c.busy:
            worker = "busy" if self._state != "starting" else "starting"
        elif alive:
            worker = "ready" if self._state != "starting" else "starting"
        elif self._state in ("starting", "error"):
            worker = self._state
        else:
            worker = "stopped"
        loaded = self._loaded if alive else None
        hello = (c.hello if alive else None) or {}
        return {"worker": worker, "model_id": loaded.get("model_id") if loaded else None,
                "active_model": self._active(),
                "device": loaded.get("device") if loaded else None,
                "device_name": (loaded or {}).get("device_name") or hello.get("device_name"),
                "precision": loaded.get("precision") if loaded else None,
                "cuda": hello.get("cuda"), "pid": c.pid if alive else None,
                "python": str(c.python_exe) if alive else None,
                "restarts": c.restarts if c is not None else 0, "error": self._error}

    def unload(self) -> None:
        """Stop the worker (frees GPU and RAM); the next call starts it again."""
        with self._lock:
            c = self._client
            self._loaded, self._pinned = None, None
            self._state = "stopped"
            if c is not None:
                c.stop()

    def release(self) -> bool:
        """Give the memory back once a batch no longer needs the model: stops the worker (3 GB of
        RAM and the GPU memory for BioCLIP 2.5) and drops the name index. False when the worker is
        in use or not running. The next call loads it again (about half a minute)."""
        with self._lock:
            c = self._client
            if c is None or not c.alive() or c.busy:
                return False
            self.unload()
            self._tol = self._tol_dir = None
        log.info("BioCLIP worker unloaded: nothing left to identify")
        return True

    def shutdown(self) -> None:
        """Stop the worker without waiting for a running call; close the caches."""
        c = self._client
        if c is not None:
            try:
                c.stop(timeout=5)
            except Exception:  # noqa: BLE001
                log.exception("worker stop failed")
        self._loaded = None
        self._state = "stopped"
        for cache in list(self._caches.values()):
            try:
                cache.close()
            except Exception:  # noqa: BLE001
                pass
        self._caches.clear()
