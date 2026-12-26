"""Offline tests for resources/models.json and the D dev tools (update_model_manifest, make_dev_pack)."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "src" / "florasort" / "resources" / "models.json"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"pbi_tool_{name}", ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def test_registry_texts_are_those_of_the_tool(registry):
    """models.json is written by tools/update_model_manifest.py: a text changed in only one of them would come back."""
    spec = {m["id"]: m for m in _load_tool("update_model_manifest").CATALOG}
    for m in registry["models"]:
        for key in ("title", "short_title", "summary", "recommended_hw", "speed_note", "citation"):
            assert m[key] == spec[m["id"]][key], (m["id"], key)


def test_registry_models(registry):
    assert registry["schema"] == 1
    models = {m["id"]: m for m in registry["models"]}
    assert list(models) == ["bioclip-1", "bioclip-2", "bioclip-2.5"]
    assert registry["default_model"] == "bioclip-2"
    expect = {"bioclip-1": (512, "tol_resize", "imageomics/TreeOfLife-10M"),
              "bioclip-2": (768, "tol_resize", "imageomics/TreeOfLife-200M"),
              "bioclip-2.5": (1024, "open_clip", "imageomics/TreeOfLife-200M")}
    for mid, m in models.items():
        dim, pre, tol_repo = expect[mid]
        assert m["dim"] == dim and m["preprocess"] == pre and m["tol"]["repo"] == tol_repo
        assert HEX40.match(m["revision"]) and HEX40.match(m["tol"]["revision"])
        names = [f["name"] for f in m["files"]]
        assert names[0] == "open_clip_config.json" and m["weights"] in names
        for f in m["files"] + [m["tol"]["npy"], m["tol"]["json"]]:
            assert HEX64.match(f["sha256"]) and f["size"] > 0
        assert m["tol"]["shape"] == [dim, m["tol"]["n_all"]] and m["tol"]["dtype"] == "<f4"
        assert 0 < m["n_plants"] < m["tol"]["n_all"]
        assert m["download_mb"] > m["disk_mb"] > 0
        assert set(m["requires"]) >= {"ram_gb", "vram_gb", "disk_gb"}
        assert set(m["fusion"]) >= {"open_s0", "open_w", "checklist_s0", "checklist_w", "calibrated"}
        from florasort.fusion import GalleryParams
        assert set(m["fusion"]) <= set(GalleryParams().to_dict())       # every key is understood
        assert m["fusion"]["calibrated"] is m["calibrated"]
        assert "（" in m["title"] and re.search(r"[一-鿿]", m["recommended_hw"] + m["speed_note"])
        assert m["license"] == "MIT" and m["citation"]
    assert models["bioclip-2"]["calibrated"] and models["bioclip-2"]["default"]
    # BioCLIP 2.5: own calibration (plant-id calibrate_model.py, 2026-12-08); BioCLIP 1 uses 2's, uncalibrated
    f25 = models["bioclip-2.5"]["fusion"]
    assert models["bioclip-2.5"]["calibrated"] and not models["bioclip-2.5"]["experimental"]
    assert f25["checklist_temperature"] > 1.5 and f25["conf_checklist_high"] > 0.9 and f25["open_s0"] < 0.85
    assert "weight_checklist" not in f25            # tuned weights did not generalize: defaults kept
    assert not models["bioclip-1"]["calibrated"] and "checklist_temperature" not in models["bioclip-1"]["fusion"]
    assert "checklist_temperature" not in models["bioclip-2"]["fusion"]   # BioCLIP 2 unchanged
    assert models["bioclip-2"]["revision"].startswith("2957b322")
    assert models["bioclip-2"]["tol"]["revision"].startswith("5f2dc493")
    assert models["bioclip-2"]["n_plants"] == 350398 and models["bioclip-2"]["tol"]["n_all"] == 867455


def test_npy_header_parse():
    tool = _load_tool("update_model_manifest")
    buf = io.BytesIO()
    np.save(buf, np.zeros((3, 7), dtype=np.float32))
    raw = buf.getvalue()
    h = tool.npy_header(raw[:256])
    assert h["shape"] == [3, 7] and h["dtype"] == "<f4" and not h["fortran_order"]
    assert h["header_bytes"] + 3 * 7 * 4 == len(raw)
    with pytest.raises(ValueError):
        tool.npy_header(b"PK\x03\x04" + b"\0" * 20)


def test_count_plants(tmp_path):
    tool = _load_tool("update_model_manifest")
    rows = [
        [["Plantae", "Tracheophyta", "Magnoliopsida", "Rosales", "Moraceae", "Ficus", "pumila"], "Climbing fig"],
        [["Plantae", "", "", "", "", "Ficus", ""], ""],             # no epithet
        [["Animalia", "Chordata", "Aves", "", "", "Passer", "montanus"], ""],
        [["Plantae", "Tracheophyta", "", "", "", "Pinus", "massoniana"], ""],
    ]
    p = tmp_path / "names.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    assert tool.count_plants(p) == (4, 2)


def test_dev_pack_helpers(tmp_path):
    tool = _load_tool("make_dev_pack")
    src = tmp_path / "blob"
    src.write_bytes(b"weights")
    dest = tmp_path / "pack" / "w.safetensors"
    dest.parent.mkdir()
    how = tool.link_file(src, dest)
    assert how in ("linked", "copied") and dest.read_bytes() == b"weights"   # copied where hard links fail
    if how == "linked":
        assert os.path.samefile(src, dest) and os.stat(dest).st_nlink == 2
    assert tool.link_file(src, dest) == "kept"

    names = np.array(["Ficus pumila", "Pinus massoniana"], dtype=object)
    fams = np.array(["Moraceae", "Pinaceae"], dtype=object)
    emb = np.random.default_rng(0).standard_normal((4, 2)).astype(np.float32)
    npz = tmp_path / "tol.npz"
    np.savez(npz, names=names, families=fams, emb=emb)
    e16, n, f = tool.convert_tol(npz, 4)
    assert e16.dtype == np.float16 and e16.shape == (4, 2) and e16.flags.c_contiguous
    assert n == ["Ficus pumila", "Pinus massoniana"] and f == ["Moraceae", "Pinaceae"]
    assert np.allclose(e16, emb, atol=1e-3)
    with pytest.raises(SystemExit):
        tool.convert_tol(npz, 8)


DEV_PACK = ROOT / ".devdata" / "models" / "bioclip-2"


@pytest.mark.skipif(not (DEV_PACK / "model.json").is_file(), reason="dev pack not built (tools/make_dev_pack.py)")
def test_dev_pack_layout(registry):
    meta = json.loads((DEV_PACK / "model.json").read_text(encoding="utf-8"))
    assert meta["id"] == "bioclip-2" and meta["fusion"]["calibrated"] is True and meta["installed_at"]
    arr = np.load(DEV_PACK / "tol_plants_f16.npy", mmap_mode="r")
    assert arr.dtype == np.float16 and arr.shape == (768, meta["n_plants"])
    tol = json.loads((DEV_PACK / "tol_plants.json").read_text(encoding="utf-8"))
    assert len(tol["names"]) == len(tol["families"]) == meta["n_plants"]
    assert tol["n_all"] == 867455 and HEX64.match(tol["source_sha256"])
    for f in meta["files"]:
        assert (DEV_PACK / f["name"]).stat().st_size == f["size"]
