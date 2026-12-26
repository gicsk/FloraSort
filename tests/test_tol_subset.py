"""bioclip.tol (SPEC 4.7 / 5.4 / 12): plant subset of synthetic ToL files, streaming JSON parser,
format checks, cancel, TolIndex lookups."""
from __future__ import annotations

import json

import numpy as np
import pytest

from florasort.bioclip import tol
from florasort.bioclip.tol import TOL_JSON, TOL_NPY, TolIndex, build_plant_subset, iter_json_array
from florasort.errors import Cancelled, PbiError

D = 10
ITEMS = [
    [["Plantae", "Tracheophyta", "Magnoliopsida", "Rosales", "Moraceae", "Ficus", "hirta"], "Hairy fig"],
    [["Animalia", "Chordata", "Aves", "Passeriformes", "Paridae", "Parus", "major"], "Great tit"],
    [["Plantae", "Tracheophyta", "Liliopsida", "Asparagales", "Orchidaceae", "Cymbidium", "ensifolium"], "建兰"],
    [["Plantae", "Tracheophyta", "Magnoliopsida", "Rosales", "Moraceae", "Ficus", ""], ""],        # no epithet
    [["Fungi", "Basidiomycota", "Agaricomycetes", "Agaricales", "Amanitaceae", "Amanita", "muscaria"], ""],
    [["Plantae", "Tracheophyta", "Magnoliopsida", "Lamiales", "Verbenaceae", "Lantana", "camara"], None],
    [["Plantae", "Tracheophyta", "Magnoliopsida", "Rosales", "", "Ficus", "pumila"], "Creeping fig"],
    [["Plantae", "", "", "", "", "", ""], ""],                                                       # kingdom only
    [["Plantae", "Tracheophyta", "Magnoliopsida", "Rosales", "Moraceae", "Ficus", "hirta"], "dup"],  # duplicate
    [["Plantae"], "short"],                                                                          # malformed
]
PLANT_COLS = [0, 2, 5, 6, 8]
NAMES = ["Ficus hirta", "Cymbidium ensifolium", "Lantana camara", "Ficus pumila", "Ficus hirta"]
FAMILIES = ["Moraceae", "Orchidaceae", "Verbenaceae", "", "Moraceae"]


def write_tol(tmp_path, *, version=(1, 0), fortran=False, items=ITEMS, bom=False, emb=None):
    n = len(items)
    if emb is None:
        emb = np.random.default_rng(5).standard_normal((D, n)).astype(np.float32)
    npy = tmp_path / "txt_emb_species.npy"
    with open(npy, "wb") as fh:
        arr = np.asfortranarray(emb) if fortran else emb
        np.lib.format.write_array(fh, arr, version=version)
    js = tmp_path / "txt_emb_species.json"
    text = json.dumps(items, ensure_ascii=False, indent=1)
    js.write_text(("﻿" if bom else "") + text, encoding="utf-8")
    return npy, js, emb


class Job:
    def __init__(self, cancel_after=None):
        self.n = 0
        self.cancel_after = cancel_after
        self.events = []

    def check(self):
        self.n += 1
        if self.cancel_after is not None and self.n > self.cancel_after:
            raise Cancelled()

    def progress(self, done=None, *, inc=0, total=None, message=None):
        self.events.append((done, total))


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_build_plant_subset(tmp_path, monkeypatch, version):
    monkeypatch.setattr(tol, "ROW_BLOCK", 3)              # several row blocks, last one partial
    npy, js, emb = write_tol(tmp_path, version=version)
    out = tmp_path / "pack"
    job = Job()
    res = build_plant_subset(npy, js, out, job, source_file="embeddings/txt_emb_species.npy",
                             source_sha256="ab" * 32, extra={"source_repo": "imageomics/TreeOfLife-200M"})
    assert res == {"n_plants": len(PLANT_COLS), "dim": D}
    sub = np.load(out / TOL_NPY)
    assert sub.dtype == np.float16 and sub.shape == (D, len(PLANT_COLS)) and sub.flags.c_contiguous
    assert np.allclose(sub.astype(np.float32), emb[:, PLANT_COLS], atol=2e-3)
    meta = json.loads((out / TOL_JSON).read_text(encoding="utf-8"))
    assert meta["names"] == NAMES and meta["families"] == FAMILIES
    assert meta["n_all"] == len(ITEMS) and meta["source_file"] == "embeddings/txt_emb_species.npy"
    assert meta["source_sha256"] == "ab" * 32 and meta["source_repo"] == "imageomics/TreeOfLife-200M"
    assert job.events[-1] == (D, D) and job.n >= 4
    assert not list(out.glob("*.tmp"))


def test_bom_json_and_mmap_readable(tmp_path):
    npy, js, emb = write_tol(tmp_path, bom=True)
    build_plant_subset(npy, js, tmp_path / "pack")
    m = np.load(tmp_path / "pack" / TOL_NPY, mmap_mode="r")
    assert m.shape == (D, len(PLANT_COLS))
    del m


def test_rejects_bad_inputs(tmp_path):
    npy, js, _ = write_tol(tmp_path, fortran=True)
    with pytest.raises(PbiError) as ei:
        build_plant_subset(npy, js, tmp_path / "a")
    assert ei.value.code == "MODEL_MISMATCH"

    npy, js, _ = write_tol(tmp_path)
    js.write_text(json.dumps(ITEMS[:-1]), encoding="utf-8")            # one name short
    with pytest.raises(PbiError) as ei:
        build_plant_subset(npy, js, tmp_path / "b")
    assert ei.value.code == "MODEL_MISMATCH" and "9 names vs 10" in ei.value.detail

    animals = [it for it in ITEMS if it[0][0] != "Plantae"]
    npy, js, _ = write_tol(tmp_path, items=animals)
    with pytest.raises(PbiError) as ei:
        build_plant_subset(npy, js, tmp_path / "c")
    assert ei.value.code == "MODEL_MISMATCH"

    npy, js, _ = write_tol(tmp_path)
    js.write_text('{"not": "an array"}', encoding="utf-8")
    with pytest.raises(PbiError):
        build_plant_subset(npy, js, tmp_path / "d")

    bad = np.ones((D, len(ITEMS)), np.float32)
    bad[2, 5] = np.nan
    npy, js, _ = write_tol(tmp_path, emb=bad)
    with pytest.raises(PbiError) as ei:
        build_plant_subset(npy, js, tmp_path / "e")
    assert ei.value.code == "MODEL_MISMATCH"
    assert not (tmp_path / "e" / TOL_NPY).exists()

    npy.write_bytes(b"garbage")
    with pytest.raises(PbiError):
        build_plant_subset(npy, js, tmp_path / "f")


def test_truncated_npy(tmp_path):
    npy, js, _ = write_tol(tmp_path)
    data = npy.read_bytes()
    npy.write_bytes(data[:-100])
    with pytest.raises(PbiError) as ei:
        build_plant_subset(npy, js, tmp_path / "pack")
    assert ei.value.code == "MODEL_MISMATCH"


def test_cancel_leaves_no_output(tmp_path, monkeypatch):
    monkeypatch.setattr(tol, "ROW_BLOCK", 2)
    npy, js, _ = write_tol(tmp_path)
    out = tmp_path / "pack"
    with pytest.raises(Cancelled):
        build_plant_subset(npy, js, out, Job(cancel_after=3))
    assert not (out / TOL_NPY).exists() and not (out / TOL_JSON).exists()
    assert not list(out.glob("*.tmp"))


@pytest.mark.parametrize("chunk", [1, 3, 7, 64, 1 << 20])
def test_iter_json_array_chunk_boundaries(tmp_path, chunk):
    items = [[["Plantae", "x", "", "", "Moraceae", "Ficus", "hirta"], "粗叶榕 \"quoted\" \\ back"],
             {"k": [1, 2, {"z": None}]}, 12345.5, "strïng]", [], True, None]
    p = tmp_path / "a.json"
    p.write_text("  \n[ " + " ,\n ".join(json.dumps(x, ensure_ascii=False) for x in items) + " ]\n",
                 encoding="utf-8")
    assert list(iter_json_array(p, chunk=chunk)) == items
    p.write_text("[]", encoding="utf-8")
    assert list(iter_json_array(p, chunk=chunk)) == []
    p.write_text("[1, 2", encoding="utf-8")
    with pytest.raises(ValueError):
        list(iter_json_array(p, chunk=chunk))
    p.write_text("[1 2]", encoding="utf-8")
    with pytest.raises(ValueError):
        list(iter_json_array(p, chunk=chunk))


def test_tol_index(tmp_path):
    npy, js, _ = write_tol(tmp_path)
    build_plant_subset(npy, js, tmp_path / "pack")
    ti = TolIndex(tmp_path / "pack")
    assert len(ti) == len(NAMES) and ti.names == NAMES and ti.families == FAMILIES and ti.n_all == len(ITEMS)
    assert ti.positions(["Ficus hirta", "Lantana camara", "Nonexistus plantus"]) == [0, 2, -1]
    # alias (e.g. the accepted name) is used only when the name itself is missing
    assert ti.positions(["Ficus erecta", "Ficus pumila"], {"Ficus erecta": "Ficus pumila",
                                                           "Ficus pumila": "Lantana camara"}) == [3, 3]
    assert ti.positions(["Foo bar"], {"Foo bar": "Baz qux"}) == [-1]
    assert ti.index("Cymbidium ensifolium") == 1 and ti.index("x") == -1
    with pytest.raises(PbiError) as ei:
        TolIndex(tmp_path / "missing")
    assert ei.value.code == "MODEL_NOT_INSTALLED"


def test_tol_index_without_families(tmp_path):
    (tmp_path / TOL_JSON).write_text(json.dumps({"names": ["A b", "C d"]}), encoding="utf-8")
    ti = TolIndex(tmp_path)
    assert ti.families == ["", ""] and ti.n_all == 2
