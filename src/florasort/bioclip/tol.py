"""Tree-of-Life text embeddings, plants only (SPEC 4.7 / 5.4).

build_plant_subset() turns the official ToL files of a model (``txt_emb_*.npy`` float32 [D, N_all]
plus the names JSON ``[[[kingdom, phylum, class, order, family, genus, epithet], common], ...]``)
into the model pack's ``tol_plants_f16.npy`` (float16 [D, N_plants], C order) and
``tol_plants.json``. Memory stays small: the names JSON is parsed one element at a time and the
matrix is read and written in row blocks (a few tens of MB), never loaded whole.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterator

import numpy as np

from ..errors import PbiError
from ..fsutil import read_json, write_json

log = logging.getLogger(__name__)

TOL_NPY = "tol_plants_f16.npy"
TOL_JSON = "tol_plants.json"
ROW_BLOCK = 8            # rows of [D, N_all] per read (8 x 867k x 4 B = 28 MB)
JSON_CHUNK = 1 << 20     # characters per read while streaming the names JSON
_LOOKAHEAD = 8           # characters needed after a decoded value before it is accepted


def iter_json_array(path: str | os.PathLike, chunk: int = JSON_CHUNK) -> Iterator:
    """Yield the elements of a top-level JSON array without loading the whole file."""
    dec = json.JSONDecoder()
    ws = " \t\r\n"
    with open(path, encoding="utf-8-sig") as fh:
        buf, pos, eof = "", 0, False

        def fill() -> bool:
            nonlocal buf, pos, eof
            data = fh.read(chunk)
            if not data:
                eof = True
                return False
            buf, pos = buf[pos:] + data, 0
            return True

        def skip_ws() -> None:
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos] in ws:
                    pos += 1
                if pos < len(buf) or not fill():
                    return

        skip_ws()
        if pos >= len(buf) or buf[pos] != "[":
            raise ValueError("names file is not a JSON array")
        pos += 1
        skip_ws()
        if pos < len(buf) and buf[pos] == "]":
            return
        while True:
            while True:
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if not fill():
                        raise
                    continue
                # a number cut by a chunk boundary ("12345" | ".5") decodes early: accept a
                # value only with some lookahead after it, or at the end of the file
                if end + _LOOKAHEAD < len(buf) or eof or not fill():
                    break
            pos = end
            yield obj
            skip_ws()
            if pos >= len(buf):
                raise ValueError("unexpected end of names file")
            c = buf[pos]
            pos += 1
            if c == "]":
                return
            if c != ",":
                raise ValueError(f"unexpected character {c!r} in names file")
            skip_ws()


def plant_name(item) -> tuple[str, str] | None:
    """("Genus epithet", family) for a Plantae entry with genus and epithet, else None."""
    try:
        taxon = item[0]
    except (TypeError, IndexError, KeyError):
        return None
    if not isinstance(taxon, list) or len(taxon) < 7 or taxon[0] != "Plantae":
        return None
    genus, epithet = taxon[5], taxon[6]
    if not genus or not epithet:
        return None
    return f"{genus} {epithet}", str(taxon[4] or "")


def _read_npy_header(fh) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(fh)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(fh)
    raise ValueError(f"unsupported .npy version {version}")


def build_plant_subset(npy: Path, names_json: Path, out_dir: Path, job=None, *, source_file: str = "",
                       source_sha256: str = "", extra: dict | None = None) -> dict:
    """Write out_dir/tol_plants_f16.npy + tol_plants.json; return {"n_plants", "dim"}.

    Keeps the columns whose names entry is kingdom "Plantae" with non-empty genus and epithet.
    Reports progress (rows done / D) to `job` and honours job.check()."""
    npy, names_json, out_dir = Path(npy), Path(names_json), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(npy, "rb") as fh:
        try:
            shape, fortran, dtype = _read_npy_header(fh)
        except ValueError as exc:
            raise PbiError("ToL 嵌入文件格式错误", code="MODEL_MISMATCH", detail=f"{npy}: {exc}") from None
        offset = fh.tell()
    if len(shape) != 2 or fortran or dtype.kind != "f":
        raise PbiError("ToL 嵌入文件格式不符", code="MODEL_MISMATCH",
                       detail=f"{npy}: shape {shape}, fortran {fortran}, dtype {dtype}")
    dim, n_all = int(shape[0]), int(shape[1])

    if job is not None:
        job.progress(done=0, total=dim, message="读取 ToL 物种名称…")
    keep: list[int] = []
    names: list[str] = []
    families: list[str] = []
    n_items = 0
    try:
        for i, item in enumerate(iter_json_array(names_json)):
            n_items += 1
            hit = plant_name(item)
            if hit is not None:
                keep.append(i)
                names.append(hit[0])
                families.append(hit[1])
            if job is not None and i % 50_000 == 0:
                job.check()
    except (ValueError, OSError) as exc:
        raise PbiError("ToL 名称文件无法解析", code="MODEL_MISMATCH", detail=f"{names_json}: {exc}") from None
    if n_items != n_all:
        raise PbiError("ToL 名称数量与嵌入列数不符", code="MODEL_MISMATCH",
                       detail=f"{n_items} names vs {n_all} columns")
    if not keep:
        raise PbiError("ToL 文件里没有找到植物", code="MODEL_MISMATCH", detail=str(names_json))

    idx = np.asarray(keep, dtype=np.int64)
    out_npy = out_dir / TOL_NPY
    tmp = out_dir / (TOL_NPY + ".tmp")
    header = {"descr": np.lib.format.dtype_to_descr(np.dtype("<f2")), "fortran_order": False,
              "shape": (dim, len(keep))}
    try:
        with open(npy, "rb") as src, open(tmp, "wb") as dst:
            np.lib.format.write_array_header_1_0(dst, header)
            for r0 in range(0, dim, ROW_BLOCK):
                if job is not None:
                    job.check()
                r1 = min(dim, r0 + ROW_BLOCK)
                src.seek(offset + r0 * n_all * dtype.itemsize)
                block = np.fromfile(src, dtype=dtype, count=(r1 - r0) * n_all)
                if block.size != (r1 - r0) * n_all:
                    raise PbiError("ToL 嵌入文件不完整", code="MODEL_MISMATCH", detail=str(npy))
                sub = block.reshape(r1 - r0, n_all)[:, idx]
                if not np.isfinite(sub).all():
                    raise PbiError("ToL 嵌入含有非有限值", code="MODEL_MISMATCH", detail=f"rows {r0}-{r1}")
                dst.write(np.ascontiguousarray(sub, dtype="<f2").tobytes())
                if job is not None:
                    job.progress(done=r1, total=dim, message=f"切出植物子集：{r1}/{dim}")
        os.replace(tmp, out_npy)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass

    meta = {"names": names, "families": families, "source_file": source_file,
            "source_sha256": source_sha256, "n_all": n_all}
    meta.update(extra or {})
    write_json(out_dir / TOL_JSON, meta, indent=None)
    log.info("ToL plant subset: %d of %d columns, dim %d -> %s", len(keep), n_all, dim, out_dir)
    return {"n_plants": len(keep), "dim": dim}


class TolIndex:
    """Plant names / families of an installed model pack, with name -> column lookup."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        data = read_json(self.model_dir / TOL_JSON)
        if not isinstance(data, dict) or not isinstance(data.get("names"), list):
            raise PbiError("模型包缺少 ToL 植物名称（tol_plants.json）", code="MODEL_NOT_INSTALLED",
                           detail=str(self.model_dir))
        self.names: list[str] = [str(n) for n in data["names"]]
        fams = data.get("families")
        self.families: list[str] = [str(f) for f in fams] if isinstance(fams, list) and \
            len(fams) == len(self.names) else [""] * len(self.names)
        self.n_all = int(data.get("n_all") or len(self.names))
        self._pos: dict[str, int] = {}
        for i, n in enumerate(self.names):
            self._pos.setdefault(n, i)

    def __len__(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self._pos.get(name, -1)

    def positions(self, names: list[str], aliases: dict[str, str] | None = None) -> list[int]:
        """Column of each name (or of its alias, e.g. the accepted name); -1 when absent.
        Duplicated names resolve to their first occurrence."""
        aliases = aliases or {}
        out = []
        for n in names:
            i = self._pos.get(n, -1)
            if i < 0 and aliases.get(n):
                i = self._pos.get(aliases[n], -1)
            out.append(i)
        return out
