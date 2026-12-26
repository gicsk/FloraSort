"""Learning layers (SPEC 4.11, 6.6): layers/<id>.pbilayer.npz.

A layer classifies a group among the user's own species and answers only when it is very sure
(max p >= threshold) and, for models that need it, the group looks like that species (fusion.LEARN_*).
Two kinds:
  prototype  W [n, D] L2-normalized rows; p = softmax(logit_scale * W @ x)
  linear     W [n, D], b [n];             p = softmax(W @ x + b)   (e.g. a head trained elsewhere)

Files are written with np.savez_compressed and read with allow_pickle=False; imports are validated
(array names, format/version, shapes, finite values, size limits) before they are stored.
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import shutil
import threading
import zipfile
from pathlib import Path

import numpy as np

from . import __version__
from .errors import BadInput, NotFound, PbiError
from .fsutil import now_iso, short_id, slug
from .fusion import LEARN_ALPHA, LEARN_THRESHOLD, LEARN_WEIGHT

log = logging.getLogger(__name__)

EXT = ".pbilayer.npz"
FORMAT, VERSION = "pbi-layer", 1
KINDS = ("prototype", "linear")
ALLOWED_ARRAYS = ("W", "b", "species", "cn", "meta")
REQUIRED_ARRAYS = ("W", "species", "meta")
MAX_BYTES = 300 * 1024 * 1024            # file size
MAX_UNCOMPRESSED = 1024 * 1024 * 1024    # sum of the arrays inside (zip-bomb guard)
MAX_SPECIES = 50_000
MAX_DIM = 4096
NORM_TOL = 0.01
DEFAULT_LOGIT_SCALE = 100.0
LAYER_ID_RE = re.compile(r"^[\w\-.()一-鿿]{1,60}$")


# -- validation ------------------------------------------------------------------------------------
def _bad(msg: str, detail: str = "") -> BadInput:
    return BadInput(msg, detail=detail)


def _as_stream(f):
    """(file object or path, size in bytes) for bytes / path / binary file object."""
    if isinstance(f, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(f)), len(f)
    if isinstance(f, (str, os.PathLike)):
        try:
            return str(f), os.path.getsize(f)
        except OSError as exc:
            raise _bad("找不到学习层文件", str(exc)) from None
    try:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(0)
    except (AttributeError, OSError) as exc:
        raise _bad("无法读取学习层文件", str(exc)) from None
    return f, size


def _rewind(src) -> None:
    if hasattr(src, "seek"):
        src.seek(0)


def _number(meta: dict, key: str, default: float, lo: float, hi: float, lo_open: bool = False) -> float:
    value = meta.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _bad(f"学习层的 {key} 不是有效数字")
    if value < lo or value > hi or (lo_open and value <= lo):
        raise _bad(f"学习层的 {key} 超出范围（{value}）")
    return float(value)


def _unicode_vector(arr, name: str, n: int) -> list[str]:
    if arr.ndim != 1 or arr.dtype.kind != "U" or arr.shape[0] != n:
        raise _bad(f"学习层的 {name} 应为长度 {n} 的字符串数组", f"{arr.dtype} {arr.shape}")
    return [str(s) for s in arr.tolist()]


def _read(f, *, check_rows: bool = True) -> tuple[dict, dict]:
    """Validate a layer file; returns (meta, arrays). Raises BadInput with a Chinese message."""
    src, size = _as_stream(f)
    if size > MAX_BYTES:
        raise _bad(f"学习层文件太大（{size / 1048576:.0f} MB，上限 {MAX_BYTES // 1048576} MB）")
    try:
        with zipfile.ZipFile(src) as zf:
            infos = zf.infolist()
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise _bad("不是有效的学习层文件（.pbilayer.npz）", str(exc)) from None
    seen, total = set(), 0
    for info in infos:
        stem = info.filename[:-4] if info.filename.endswith(".npy") else None
        if stem not in ALLOWED_ARRAYS or stem in seen:
            raise _bad("学习层文件里有不允许的内容", info.filename)
        seen.add(stem)
        total += info.file_size
    if total > MAX_UNCOMPRESSED:
        raise _bad("学习层文件解压后太大")
    missing = [a for a in REQUIRED_ARRAYS if a not in seen]
    if missing:
        raise _bad("学习层文件缺少必要的数组：" + "、".join(missing))

    _rewind(src)
    arrays: dict[str, np.ndarray] = {}
    try:
        with np.load(src, allow_pickle=False) as z:
            for name in seen:
                arrays[name] = z[name]
    except ValueError as exc:   # object arrays need pickle: refused
        raise _bad("学习层文件包含不允许的对象数据（pickle），已拒绝", str(exc)) from None
    except Exception as exc:
        raise _bad("学习层文件已损坏，无法读取", f"{type(exc).__name__}: {exc}") from None

    m = arrays["meta"]
    if m.shape != () or m.dtype.kind != "U":
        raise _bad("学习层的 meta 应为 JSON 字符串")
    try:
        meta = json.loads(str(m[()]))
    except ValueError:
        raise _bad("学习层的 meta 不是有效的 JSON") from None
    if not isinstance(meta, dict):
        raise _bad("学习层的 meta 不是 JSON 对象")
    if meta.get("format") != FORMAT or meta.get("version") != VERSION:
        raise _bad(f"不支持的学习层格式（需要 {FORMAT} 第 {VERSION} 版）",
                   f"format={meta.get('format')!r} version={meta.get('version')!r}")
    kind = meta.get("kind")
    if kind not in KINDS:
        raise _bad(f"未知的学习层类型：{kind}")
    model_id = meta.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 100:
        raise _bad("学习层缺少 model_id")

    W = arrays["W"]
    if W.ndim != 2 or W.dtype.kind != "f":
        raise _bad("学习层的 W 应为二维浮点数组", f"{W.dtype} {W.shape}")
    n, dim = (int(x) for x in W.shape)
    if not 1 <= n <= MAX_SPECIES:
        raise _bad(f"学习层的物种数应在 1–{MAX_SPECIES} 之间（现为 {n}）")
    if not 1 <= dim <= MAX_DIM:
        raise _bad(f"学习层的特征维度不合理（{dim}）")
    if meta.get("dim") != dim:
        raise _bad(f"学习层的维度与 meta 不符（W 为 {dim}，meta 为 {meta.get('dim')}）")
    if "n_species" in meta and meta["n_species"] != n:
        raise _bad(f"学习层的物种数与 meta 不符（{n} ≠ {meta['n_species']}）")
    Wf = W.astype(np.float32)
    if not np.isfinite(Wf).all():
        raise _bad("学习层的 W 含有无穷大或 NaN")

    species = _unicode_vector(arrays["species"], "species", n)
    if any(not s.strip() for s in species):
        raise _bad("学习层里有空的物种名")
    cn = _unicode_vector(arrays["cn"], "cn", n) if "cn" in arrays else [""] * n

    if kind == "prototype":
        if "b" in arrays:
            raise _bad("prototype 学习层不应包含 b")
        if check_rows:
            norms = np.linalg.norm(Wf, axis=1)
            if np.abs(norms - 1.0).max() > NORM_TOL:
                raise _bad("prototype 学习层的 W 每行都应已 L2 归一化")
        meta["logit_scale"] = _number(meta, "logit_scale", DEFAULT_LOGIT_SCALE, 0.0, 1e4, lo_open=True)
    else:
        if "b" not in arrays:
            raise _bad("linear 学习层缺少 b")
        b = arrays["b"]
        if b.shape != (n,) or b.dtype.kind != "f" or not np.isfinite(b.astype(np.float64)).all():
            raise _bad(f"linear 学习层的 b 应为长度 {n} 的有限浮点数组")

    meta["threshold"] = _number(meta, "threshold", LEARN_THRESHOLD, 0.0, 1.0, lo_open=True)
    meta["weight"] = _number(meta, "weight", LEARN_WEIGHT, 0.0, 100.0)
    meta["dim"], meta["n_species"] = dim, n
    name = meta.get("name")
    meta["name"] = name.strip()[:100] if isinstance(name, str) and name.strip() else ""
    for key in ("created", "app_version", "note"):
        if not isinstance(meta.get(key, ""), str):
            meta[key] = str(meta[key])
    arrays["W"], arrays["species"], arrays["cn"] = Wf, species, cn
    return meta, arrays


def validate_npz(f) -> dict:
    """Check a layer file (path, bytes or binary file object); returns its meta, else BadInput."""
    return _read(f)[0]


# -- layer -----------------------------------------------------------------------------------------
class Layer:
    def __init__(self, lid: str, meta: dict, arrays: dict):
        self.id = lid
        self.meta = meta
        self.name: str = meta.get("name") or lid
        self.kind: str = meta["kind"]
        self.model_id: str = meta["model_id"]
        self.dim: int = int(meta["dim"])
        self.species: list[str] = list(arrays["species"])
        self.cn: list[str] = list(arrays["cn"])
        self.W: np.ndarray = np.asarray(arrays["W"], dtype=np.float32)
        b = arrays.get("b")
        self.b: np.ndarray | None = None if b is None else np.asarray(b, dtype=np.float32)
        self.threshold: float = float(meta["threshold"])
        self.weight: float = float(meta["weight"])

    @property
    def logit_scale(self) -> float:
        return float(self.meta.get("logit_scale", DEFAULT_LOGIT_SCALE))

    def probs(self, x: np.ndarray, logit_scale: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.dim:
            raise PbiError(f"学习层的维度（{self.dim}）与图像特征（{x.shape[0]}）不符", code="MODEL_MISMATCH")
        if self.kind == "prototype":
            z = float(logit_scale or self.logit_scale) * (self.W @ x)
        else:
            z = self.W @ x + self.b
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def predict(self, x: np.ndarray, logit_scale: float | None = None, min_sim: float = 0.0) -> list[tuple[str, float]]:
        """[(species, p)] when max p >= threshold, else []. x: the group's normalized embedding.
        logit_scale defaults to the one stored in the layer; min_sim: the least cosine between x and the
        species' row, without which the plant is none of the layer's (both prototype only)."""
        p = self.probs(x, logit_scale)
        i = int(p.argmax())
        conf = float(p[i])
        if conf < self.threshold:
            return []
        if self.kind == "prototype" and float(self.W[i] @ np.asarray(x, dtype=np.float32).reshape(-1)) < min_sim:
            return []
        return [(self.species[i], conf)]


def _unit_rows(m: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization like torch.nn.functional.normalize (zero rows stay zero)."""
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, eps)


# -- store -----------------------------------------------------------------------------------------
class LayerStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.RLock()
        self._meta_cache: dict[str, tuple[tuple[int, int], dict]] = {}

    # -- files ---------------------------------------------------------------------------------
    def path(self, lid: str) -> Path:
        """Path of a layer file; the id is checked so it can never leave the layers folder."""
        if not isinstance(lid, str) or not LAYER_ID_RE.match(lid) or lid in (".", ".."):
            raise NotFound("找不到这个学习层")
        root = self.root.resolve()
        p = (root / f"{lid}{EXT}").resolve()
        if p.parent != root:
            raise NotFound("找不到这个学习层")
        return p

    def _ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(f.name[:-len(EXT)] for f in self.root.iterdir()
                      if f.is_file() and f.name.endswith(EXT) and LAYER_ID_RE.match(f.name[:-len(EXT)]))

    def _meta(self, lid: str) -> dict:
        p = self.path(lid)
        st = p.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._meta_cache.get(lid)
            if hit and hit[0] == stamp:
                return hit[1]
        meta = validate_npz(p)
        with self._lock:
            self._meta_cache[lid] = (stamp, meta)
        return meta

    def _new_id(self, base: str) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        for _ in range(100):
            lid = short_id(base or "layer")
            if LAYER_ID_RE.match(lid) and not (self.root / f"{lid}{EXT}").exists():
                return lid
        raise PbiError("无法生成学习层编号")

    def _write_bytes(self, lid: str, data: bytes) -> Path:
        p = self.path(lid)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, p)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return p

    @staticmethod
    def _pack(meta: dict, W: np.ndarray, species: list[str], cn: list[str], b: np.ndarray | None = None) -> bytes:
        arrays = {"W": np.asarray(W, dtype=np.float16), "species": np.array(species, dtype="<U100"),
                  "cn": np.array(cn, dtype="<U50"), "meta": np.array(json.dumps(meta, ensure_ascii=False))}
        if b is not None:
            arrays["b"] = np.asarray(b, dtype=np.float32)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return buf.getvalue()

    # -- listing -------------------------------------------------------------------------------
    @staticmethod
    def _item(lid: str, meta: dict, active_model: str | None, size: int | None = None) -> dict:
        return {"id": lid, "name": meta.get("name") or lid, "kind": meta["kind"], "model_id": meta["model_id"],
                "dim": meta["dim"], "n_species": meta["n_species"], "n_photos": meta.get("n_photos"),
                "threshold": meta["threshold"], "weight": meta["weight"], "created": meta.get("created", ""),
                "note": meta.get("note", ""), "size": size,
                "compatible": bool(active_model) and meta["model_id"] == active_model}

    def list(self, active_model: str | None = None) -> list[dict]:
        """All valid layers, newest first. compatible = built for the active model."""
        out = []
        for lid in self._ids():
            try:
                meta = self._meta(lid)
                out.append(self._item(lid, meta, active_model, self.path(lid).stat().st_size))
            except (PbiError, OSError) as exc:
                log.warning("layer %s skipped: %s", lid, getattr(exc, "detail", "") or exc)
        out.sort(key=lambda it: (it["created"], it["id"]), reverse=True)
        return out

    def get(self, lid: str, active_model: str | None = None) -> dict:
        p = self.path(lid)
        if not p.is_file():
            raise NotFound("找不到这个学习层")
        return self._item(lid, self._meta(lid), active_model, p.stat().st_size)

    def load(self, lid: str) -> Layer:
        p = self.path(lid)
        if not p.is_file():
            raise NotFound("找不到这个学习层")
        meta, arrays = _read(p)
        return Layer(lid, meta, arrays)

    # -- import / export / delete ---------------------------------------------------------------
    def import_bytes(self, data: bytes, filename: str, *, active_model: str | None = None) -> dict:
        """Validate and store an uploaded layer; returns its list item."""
        meta = validate_npz(data)
        stem = Path(filename or "").name
        for suffix in (EXT, ".npz"):
            if stem.lower().endswith(suffix):
                stem = stem[:-len(suffix)]
                break
        with self._lock:
            lid = self._new_id(meta.get("name") or stem or "layer")
            self._write_bytes(lid, bytes(data))
        log.info("layer %s imported (%s, %s, %d species)", lid, meta["kind"], meta["model_id"], meta["n_species"])
        return self.get(lid, active_model)

    def export_to(self, lid: str, dest_dir: str) -> str:
        """Copy the layer file into dest_dir (never overwriting); returns the new path."""
        src = self.path(lid)
        if not src.is_file():
            raise NotFound("找不到这个学习层")
        if not dest_dir:
            raise BadInput("请指定导出到哪个文件夹")
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        base = slug(self._meta(lid).get("name") or lid, 60)
        target, n = dest / f"{base}{EXT}", 2
        while target.exists():
            target, n = dest / f"{base} ({n}){EXT}", n + 1
        shutil.copyfile(src, target)
        return str(target)

    def delete(self, lid: str) -> None:
        p = self.path(lid)
        if not p.is_file():
            raise NotFound("找不到这个学习层")
        p.unlink()
        with self._lock:
            self._meta_cache.pop(lid, None)

    # -- building ------------------------------------------------------------------------------
    @staticmethod
    def _aliases(library, species: list[str]) -> dict[str, str]:
        """Accepted names (for finding species in BioCLIP's label set), via the library's resolver."""
        resolver = getattr(library, "resolver", None) or getattr(library, "names", None)
        out: dict[str, str] = {}
        if resolver is None:
            return out
        for s in species:
            try:
                acc = resolver.accepted(s).get("name")
            except Exception:
                continue
            if acc and acc != s:
                out[s] = acc
        return out

    @staticmethod
    def _rows(library, species: list[str], n_photos: np.ndarray) -> tuple[list[int], np.ndarray]:
        """(species that get a row, row of each species). Two names of one species ("Polygonum muricatum",
        "Persicaria muricata") share a row, under the name with more photos: as two rows they would halve
        each other's probability, and neither would ever reach the threshold."""
        key_of = getattr(getattr(library, "resolver", None), "canonical_key", None)
        first: dict[str, int] = {}
        keys = []
        for i, s in enumerate(species):
            try:
                key = key_of(s) if key_of else s
            except Exception:
                key = s
            keys.append(key)
            if key not in first or n_photos[i] > n_photos[first[key]]:
                first[key] = i
        kept = sorted(first.values())
        row = {i: r for r, i in enumerate(kept)}
        return kept, np.array([row[first[k]] for k in keys], dtype=np.int64)

    def build_prototype(self, library, engine, name, alpha=LEARN_ALPHA, threshold=LEARN_THRESHOLD,
                        weight=LEARN_WEIGHT, job=None, *, aliases: dict | None = None, note: str = "") -> dict:
        """W = normalize(E_arch + alpha * normalize(sum of each species' photo embeddings)) over the
        library's species (species without embedded photos keep their text embedding)."""
        name = (name or "").strip()[:100] or "学习层"
        if not (0 < float(threshold) <= 1) or float(alpha) < 0 or not (0 <= float(weight) <= 100):
            raise BadInput("学习层参数不合理：阈值应在 0–1 之间，alpha 和权重不能为负")
        if job is not None:
            job.stage("prepare", "加载模型和参考图库")
        ok, reason = engine.available()
        if not ok:
            raise PbiError(reason or "本地 BioCLIP 模型不可用", code="MODEL_NOT_INSTALLED")
        engine.ensure_loaded(job)
        model_id, dim = engine.model_id, int(engine.dim)
        gallery = library.gallery(model_id, engine.emb_cache())
        if gallery is None:
            raise BadInput("参考图库里还没有已计算特征的照片：请先扫描图库并“计算特征”")
        species = list(gallery.species)
        if not species:
            raise BadInput("参考图库里没有带学名的物种")
        if aliases is None:
            aliases = self._aliases(library, species)
        if job is not None:
            job.check()
            job.stage("text", "计算物种名称特征", total=len(species))
        E, _encoded = engine.label_matrix(species, aliases)
        E = np.asarray(E, dtype=np.float32)
        if E.shape != (dim, len(species)):
            raise PbiError("物种名称特征的形状不对", detail=f"{E.shape} != {(dim, len(species))}")
        if job is not None:
            job.progress(len(species))
            job.check()
            job.stage("build", "生成学习层", total=1)
        idx = np.asarray(gallery.photo_species, dtype=np.int64)
        photo_emb = np.asarray(gallery.photo_emb, dtype=np.float32).reshape(len(idx), -1)
        kept, row_of = self._rows(library, species, np.bincount(idx, minlength=len(species)))
        species, E, idx = [species[i] for i in kept], E[:, kept], row_of[idx]
        sums = np.zeros((len(species), dim), dtype=np.float32)
        if len(idx):
            np.add.at(sums, idx, photo_emb)
        W = _unit_rows(E.T + float(alpha) * _unit_rows(sums))
        cn = []
        for s in species:
            try:
                cn.append(library.cn_name(s) or "")
            except Exception:
                cn.append("")
        meta = {"format": FORMAT, "version": VERSION, "kind": "prototype", "model_id": model_id, "dim": dim,
                "n_species": len(species), "n_photos": int(len(idx)), "alpha": float(alpha),
                "threshold": float(threshold), "weight": float(weight),
                "logit_scale": float(engine.logit_scale), "name": name, "created": now_iso(),
                "app_version": __version__, "note": note,
                "n_species_with_photos": int(np.count_nonzero(np.bincount(idx, minlength=len(species))))}
        data = self._pack(meta, W, species, cn)
        validate_npz(data)   # never store a file we would refuse to load
        with self._lock:
            lid = self._new_id(name)
            self._write_bytes(lid, data)
        if job is not None:
            job.progress(1, message=f"{name}：{len(species)} 种，{len(idx)} 张照片")
        log.info("layer %s built: %d species, %d photos, model %s", lid, len(species), len(idx), model_id)
        return self.get(lid, model_id)
