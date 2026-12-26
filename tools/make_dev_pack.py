"""Build the developer model pack ``.devdata/models/bioclip-2/`` from local files only.

* ``open_clip_config.json`` and ``open_clip_model.safetensors`` come from the local Hugging Face
  cache (``models--imageomics--bioclip-2/snapshots/<rev>/``). Those entries are symlinks into
  ``blobs/``; they are resolved and hard-linked (``os.link``), never copied unless linking fails.
* ``tol_plantae.npz`` from the old plant-id tool (names, families, emb [D, N] float32) is converted
  into ``tol_plants_f16.npy`` (float16 [D, N], C order) + ``tol_plants.json``.
* ``model.json`` = the bioclip-2 entry of ``resources/models.json`` + install info.

Usage (from the project root):
    .venv-build/Scripts/python.exe tools/make_dev_pack.py [--out DIR] [--npz PATH] [--verify-source]

Afterwards set for worker tests:
    PBI_TEST_MODEL_DIR=<project>/.devdata/models/bioclip-2
    PBI_WORKER_PYTHON=D:/plant-id/.venv/Scripts/python.exe
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "bioclip-2"
REGISTRY = ROOT / "src" / "florasort" / "resources" / "models.json"
DEFAULT_OUT = ROOT / ".devdata" / "models" / MODEL_ID
HF_CACHE = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache" / "huggingface" / "hub")
PLANT_ID_DATA = Path(r"D:\plant-id\data")
DEFAULT_NPZ = PLANT_ID_DATA / "tol_plantae.npz"


def now_iso() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def app_version() -> str:
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from florasort import __version__  # type: ignore

        return __version__
    except Exception:
        return "1.0"
    finally:
        sys.path.pop(0)


def write_json(path: Path, obj: Any, indent: int | None = 1) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def registry_entry(model_id: str) -> dict:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for m in reg["models"]:
        if m["id"] == model_id:
            return m
    raise SystemExit(f"{model_id} not found in {REGISTRY}; run tools/update_model_manifest.py first")


def find_snapshot(entry: dict) -> Path:
    org, name = entry["repo"].split("/", 1)
    snaps = HF_CACHE / f"models--{org}--{name}" / "snapshots"
    preferred = snaps / entry["revision"]
    needed = [f["name"] for f in entry["files"]]
    candidates = [preferred] + sorted(p for p in snaps.glob("*") if p != preferred)
    for snap in candidates:
        if all((snap / n).exists() for n in needed):
            if snap != preferred:
                print(f"WARNING: using snapshot {snap.name}, registry pins {entry['revision']}")
            return snap
    raise SystemExit(f"no HF cache snapshot with {needed} under {snaps}")


def link_file(src: Path, dest: Path) -> str:
    """Hard-link src to dest (replacing dest). Returns 'kept' | 'linked' | 'copied'."""
    if dest.exists():
        if os.path.samefile(src, dest):
            return "kept"
        dest.unlink()
    try:
        os.link(src, dest)
        return "linked"
    except OSError as e:
        print(f"WARNING: hard link failed ({e}); copying {src.name}")
        shutil.copy2(src, dest)
        return "copied"


def verify_file(real: Path, meta: dict) -> None:
    size = real.stat().st_size
    if size != meta["size"]:
        raise SystemExit(f"{real}: size {size} != registry {meta['size']}")
    # LFS blobs in the HF cache are named by their sha256; small files need hashing.
    digest = real.name if len(real.name) == 64 else sha256_file(real)
    if digest != meta["sha256"]:
        raise SystemExit(f"{real}: sha256 {digest} != registry {meta['sha256']}")


def convert_tol(npz: Path, dim: int) -> tuple[np.ndarray, list[str], list[str]]:
    # Local file written by the old plant-id tool; object arrays need allow_pickle.
    z = np.load(npz, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    families = [str(x) for x in z["families"]]
    emb = z["emb"]
    if emb.shape != (dim, len(names)) or len(families) != len(names):
        raise SystemExit(f"{npz}: emb {emb.shape}, {len(names)} names, {len(families)} families; expected dim {dim}")
    if not np.isfinite(emb).all():
        raise SystemExit(f"{npz}: non-finite values in emb")
    return np.ascontiguousarray(emb.astype(np.float16)), names, families


def verify_against_source(entry: dict, names: list[str], emb16: np.ndarray, sample: int = 64) -> None:
    """Re-derive the plant subset from the full ToL (local npy + HF-cached json) and compare."""
    tol = entry["tol"]
    org, repo = tol["repo"].split("/", 1)
    json_blob = HF_CACHE / f"datasets--{org}--{repo}" / "blobs" / tol["json"]["sha256"]
    npy = PLANT_ID_DATA / "tol" / "txt_emb_species.npy"
    if not json_blob.is_file() or not npy.is_file():
        print(f"verify-source skipped: need {json_blob} and {npy}")
        return
    if npy.stat().st_size != tol["npy"]["size"]:
        raise SystemExit(f"{npy}: size differs from registry {tol['npy']['name']}")
    with open(json_blob, encoding="utf-8") as fh:
        all_names = json.load(fh)
    keep = [i for i, item in enumerate(all_names)
            if item[0] and item[0][0] == "Plantae" and len(item[0]) >= 7 and item[0][5] and item[0][6]]
    derived = [f"{all_names[i][0][5]} {all_names[i][0][6]}" for i in keep]
    if derived != names:
        raise SystemExit("verify-source: plant names differ from the full ToL subset")
    full = np.load(npy, mmap_mode="r")
    rng = np.random.default_rng(0)
    cols = np.sort(rng.choice(len(keep), size=min(sample, len(keep)), replace=False))
    ref = np.asarray(full[:, [keep[c] for c in cols]], dtype=np.float32)
    err = np.abs(ref - emb16[:, cols].astype(np.float32)).max()
    if err > 1e-3:
        raise SystemExit(f"verify-source: max abs diff {err:.2e} on sampled columns")
    print(f"verify-source OK: {len(keep)} plant columns, sampled max abs diff {err:.1e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--npz", default=str(DEFAULT_NPZ))
    ap.add_argument("--verify-source", action="store_true",
                    help="cross-check the subset against the full ToL npy/json (slow, ~1 min)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    entry = registry_entry(MODEL_ID)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    snap = find_snapshot(entry)
    for meta in entry["files"]:
        real = Path(os.path.realpath(snap / meta["name"]))
        verify_file(real, meta)
        how = link_file(real, out / meta["name"])
        print(f"{meta['name']}: {how} <- {real}")

    print(f"converting {args.npz} ...", flush=True)
    emb16, names, families = convert_tol(Path(args.npz), entry["dim"])
    if args.verify_source:
        verify_against_source(entry, names, emb16)
    tmp = out / "tol_plants_f16.npy.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, emb16)
    os.replace(tmp, out / "tol_plants_f16.npy")
    write_json(out / "tol_plants.json", {
        "names": names,
        "families": families,
        "source_file": entry["tol"]["npy"]["name"],
        "source_sha256": entry["tol"]["npy"]["sha256"],
        "source_repo": entry["tol"]["repo"],
        "source_revision": entry["tol"]["revision"],
        "n_all": entry["tol"]["n_all"],
    }, indent=None)

    manifest = dict(entry)
    manifest.update({
        "n_plants": len(names),
        "installed_at": now_iso(),
        "app_version": app_version(),
        "installed_by": "tools/make_dev_pack.py",
    })
    write_json(out / "model.json", manifest)
    print(f"tol_plants_f16.npy: float16 {list(emb16.shape)}; model.json written")
    print(f"dev pack ready: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
