"""layers.py: *.pbilayer.npz build / import / export / validate / predict (SPEC 4.11, 6.6)."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from fakes import FakeEngine, name_vector
from florasort import layers as layers_mod
from florasort.errors import BadInput, NotFound, PbiError
from florasort.layers import Layer, LayerStore, validate_npz
from florasort.library import Gallery

DIM = 32


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def meta(**kw) -> dict:
    m = {"format": "pbi-layer", "version": 1, "kind": "prototype", "model_id": "bioclip-2", "dim": DIM,
         "n_species": 3, "n_photos": 0, "alpha": 1.0, "threshold": 0.9, "weight": 3.0, "logit_scale": 100.0,
         "name": "测试层", "created": "2026-11-18T10:00:00", "app_version": "1.0", "note": ""}
    m.update(kw)
    return m


def npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def proto_arrays(n=3, dim=DIM, **meta_kw) -> dict:
    W = unit(np.random.default_rng(0).standard_normal((n, dim)))
    return {"W": W.astype(np.float16), "species": np.array([f"Genus sp{i}" for i in range(n)], dtype="<U100"),
            "cn": np.array([f"物种{i}" for i in range(n)], dtype="<U50"),
            "meta": np.array(json.dumps(meta(n_species=n, dim=dim, **meta_kw), ensure_ascii=False))}


# -- validation ---------------------------------------------------------------------------------------
def test_validate_good_prototype():
    m = validate_npz(npz_bytes(proto_arrays()))
    assert m["kind"] == "prototype" and m["dim"] == DIM and m["n_species"] == 3 and m["threshold"] == 0.9


@pytest.mark.parametrize("mutate, message", [
    (lambda a: a.update(extra=np.zeros(3)), "不允许"),
    (lambda a: a.pop("meta"), "缺少"),
    (lambda a: a.pop("species"), "缺少"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(format="other")))), "格式"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(version=2)))), "格式"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(kind="tree")))), "类型"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(dim=DIM + 1)))), "维度"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(n_species=4)))), "物种数"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(model_id="")))), "model_id"),
    (lambda a: a.update(meta=np.array(json.dumps(meta(threshold=1.5)))), "threshold"),
    (lambda a: a.update(meta=np.array("not json")), "JSON"),
    (lambda a: a.update(W=np.full((3, DIM), np.nan, dtype=np.float16)), "NaN"),
    (lambda a: a.update(W=(2 * a["W"].astype(np.float32)).astype(np.float16)), "归一化"),
    (lambda a: a.update(W=a["W"][:, :, None]), "二维"),
    (lambda a: a.update(species=np.array(["a", "b"], dtype="<U100")), "species"),
    (lambda a: a.update(species=np.array(["a", "", "c"], dtype="<U100")), "空"),
    (lambda a: a.update(cn=np.array([1, 2, 3])), "cn"),
    (lambda a: a.update(b=np.zeros(3, dtype=np.float32)), "不应包含 b"),
])
def test_validate_rejects(mutate, message):
    arrays = proto_arrays()
    mutate(arrays)
    with pytest.raises(BadInput) as ei:
        validate_npz(npz_bytes(arrays))
    assert message in ei.value.message


def test_validate_rejects_pickle_and_junk(tmp_path):
    arrays = proto_arrays()
    arrays["species"] = np.array(["Genus sp0", "Genus sp1", {"evil": 1}], dtype=object)
    with pytest.raises(BadInput) as ei:
        validate_npz(npz_bytes(arrays))          # numpy pickles object arrays when saving
    assert "pickle" in ei.value.message
    with pytest.raises(BadInput):
        validate_npz(b"not a zip file")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("W.npy", b"\x93NUMPY garbage")
        zf.writestr("species.npy", b"x")
        zf.writestr("meta.npy", b"x")
    with pytest.raises(BadInput):
        validate_npz(buf.getvalue())
    with pytest.raises(BadInput):
        validate_npz(tmp_path / "missing.pbilayer.npz")


def test_validate_size_limits(monkeypatch):
    data = npz_bytes(proto_arrays())
    monkeypatch.setattr(layers_mod, "MAX_BYTES", len(data) - 1)
    with pytest.raises(BadInput) as ei:
        validate_npz(data)
    assert "太大" in ei.value.message
    monkeypatch.setattr(layers_mod, "MAX_BYTES", 300 * 1024 * 1024)
    monkeypatch.setattr(layers_mod, "MAX_SPECIES", 2)
    with pytest.raises(BadInput):
        validate_npz(data)


def test_validate_linear_needs_b():
    arrays = proto_arrays()
    arrays["meta"] = np.array(json.dumps(meta(kind="linear")))
    with pytest.raises(BadInput) as ei:
        validate_npz(npz_bytes(arrays))
    assert "缺少 b" in ei.value.message
    arrays["b"] = np.array([0.0, np.inf, 0.0], dtype=np.float32)
    with pytest.raises(BadInput):
        validate_npz(npz_bytes(arrays))
    arrays["b"] = np.zeros(3, dtype=np.float32)
    assert validate_npz(npz_bytes(arrays))["kind"] == "linear"


# -- store: import / export / list / delete -----------------------------------------------------------
def test_import_export_roundtrip(tmp_path):
    store = LayerStore(tmp_path / "layers")
    data = npz_bytes(proto_arrays())
    item = store.import_bytes(data, "云开山.pbilayer.npz")
    assert item["name"] == "测试层" and item["kind"] == "prototype" and item["n_species"] == 3
    assert item["compatible"] is False                      # no active model given
    lid = item["id"]
    assert (tmp_path / "layers" / f"{lid}.pbilayer.npz").is_file()
    [listed] = store.list(active_model="bioclip-2")
    assert listed["id"] == lid and listed["compatible"] is True
    assert store.list(active_model="bioclip-1")[0]["compatible"] is False
    for key in ("id", "name", "kind", "model_id", "dim", "n_species", "n_photos", "threshold", "weight",
                "created", "compatible"):
        assert key in listed

    out1 = store.export_to(lid, str(tmp_path / "export"))
    out2 = store.export_to(lid, str(tmp_path / "export"))
    assert out1 != out2 and out1.endswith(".pbilayer.npz") and " (2)" in out2
    again = store.import_bytes(open(out1, "rb").read(), "copy.npz")
    assert again["id"] != lid
    assert store.load(again["id"]).species == store.load(lid).species
    assert len(store.list()) == 2

    store.delete(lid)
    assert [it["id"] for it in store.list()] == [again["id"]]
    with pytest.raises(NotFound):
        store.load(lid)
    with pytest.raises(BadInput):
        store.export_to(again["id"], "")


def test_import_rejects_bad_files_and_keeps_nothing(tmp_path):
    store = LayerStore(tmp_path / "layers")
    arrays = proto_arrays()
    arrays["W"] = np.full((3, DIM), np.inf, dtype=np.float16)
    with pytest.raises(BadInput):
        store.import_bytes(npz_bytes(arrays), "bad.npz")
    assert store.list() == []


def test_model_mismatch_is_imported_but_incompatible(tmp_path):
    store = LayerStore(tmp_path / "layers")
    item = store.import_bytes(npz_bytes(proto_arrays(model_id="bioclip-1")), "old.npz", active_model="bioclip-2")
    assert item["model_id"] == "bioclip-1" and item["compatible"] is False


@pytest.mark.parametrize("bad_id", ["../x", "..", "a/b", "a\\b", "", "x" * 61, "c:evil"])
def test_ids_cannot_escape(tmp_path, bad_id):
    store = LayerStore(tmp_path / "layers")
    with pytest.raises(NotFound):
        store.load(bad_id)
    with pytest.raises(NotFound):
        store.delete(bad_id)


def test_corrupt_file_in_folder_is_skipped(tmp_path):
    store = LayerStore(tmp_path / "layers")
    store.import_bytes(npz_bytes(proto_arrays()), "ok.npz")
    (tmp_path / "layers" / "broken.pbilayer.npz").write_bytes(b"junk")
    assert len(store.list()) == 1


# -- prediction -----------------------------------------------------------------------------------------
def test_prototype_predict_and_threshold(tmp_path):
    store = LayerStore(tmp_path / "layers")
    arrays = proto_arrays()
    lid = store.import_bytes(npz_bytes(arrays), "p.npz")["id"]
    layer = store.load(lid)
    assert isinstance(layer, Layer) and layer.W.dtype == np.float32 and layer.b is None
    x = unit(arrays["W"][1].astype(np.float32))
    [(sp, p)] = layer.predict(x, 100.0)
    assert sp == "Genus sp1" and p >= 0.9
    assert layer.predict(x, 1.0) == []                     # low logit scale: not sure enough
    assert layer.predict(x) == layer.predict(x, 100.0)     # default = stored logit_scale
    W = arrays["W"].astype(np.float32)
    z = 100.0 * (W @ x)
    p_ref = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    np.testing.assert_allclose(layer.probs(x, 100.0), p_ref, rtol=1e-5)
    with pytest.raises(PbiError) as ei:
        layer.predict(np.ones(DIM + 1, dtype=np.float32), 100.0)
    assert ei.value.code == "MODEL_MISMATCH"


def test_a_plant_unlike_every_species_gets_no_answer(tmp_path):
    """The probability only compares the layer's species, so it is as high for a plant that is none of them."""
    store = LayerStore(tmp_path / "layers")
    arrays = proto_arrays()
    layer = store.load(store.import_bytes(npz_bytes(arrays), "p.npz")["id"])
    W = arrays["W"].astype(np.float32)
    away = np.random.default_rng(1).standard_normal(DIM)
    away -= np.linalg.pinv(W) @ (W @ away)                  # unlike all three
    x = unit(0.5 * unit(W[1]) + unit(away))
    [(sp, p)] = layer.predict(x)
    assert sp == "Genus sp1" and p > 0.98 and W[1] @ x < 0.6
    assert layer.predict(x, min_sim=0.76) == [] and layer.predict(unit(W[1]), min_sim=0.76)[0][0] == "Genus sp1"
    linear = Layer("l", meta(kind="linear", threshold=0.1), {"W": W, "b": np.zeros(3), "species": ["A a", "B b", "C c"], "cn": [""] * 3})
    assert linear.predict(x, min_sim=0.76)                  # rows of a linear head are no pictures of a species


def test_the_default_weight_is_the_same_everywhere():
    from pathlib import Path

    from florasort import cli, fusion
    html = (Path(layers_mod.__file__).parent / "ui" / "library.html").read_text(encoding="utf-8")
    assert f'id="lW" value="{fusion.LEARN_WEIGHT}"' in html and f'num("#lW", {fusion.LEARN_WEIGHT})' in html
    assert cli.build_parser().parse_args(["layer", "build", "x"]).weight == fusion.LEARN_WEIGHT


def test_linear_head_predict(tmp_path):
    rng = np.random.default_rng(3)
    n, dim = 4, 16
    W = rng.standard_normal((n, dim)).astype(np.float32) * 3
    b = np.array([0.0, 0.5, -0.5, 0.0], dtype=np.float32)
    arrays = {"W": W.astype(np.float16), "b": b, "species": np.array(["A a", "B b", "C c", "D d"], dtype="<U100"),
              "meta": np.array(json.dumps(meta(kind="linear", dim=dim, n_species=n, threshold=0.6)))}
    store = LayerStore(tmp_path / "layers")
    layer = store.load(store.import_bytes(npz_bytes(arrays), "head.npz")["id"])
    assert layer.kind == "linear" and layer.cn == [""] * n
    for _ in range(20):
        x = unit(rng.standard_normal(dim))
        z = W.astype(np.float16).astype(np.float32) @ x + b
        p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        got = layer.predict(x, 100.0)                       # logit_scale is ignored for linear heads
        if p.max() >= 0.6:
            assert got == [(layer.species[int(p.argmax())], pytest.approx(float(p.max()), rel=1e-5))]
        else:
            assert got == []


# -- building from the library ----------------------------------------------------------------------------
class FakeLibrary:
    def __init__(self, gallery, cn=None):
        self._gallery = gallery
        self.cn = cn or {}
        self.resolver = None

    def gallery(self, model_id, emb):
        return self._gallery

    def cn_name(self, sci):
        return self.cn.get(sci, "")


def test_build_prototype(tmp_path):
    engine = FakeEngine(cache_dir=None, dim=DIM, model_id="bioclip-2")
    species = ["Ficus hirta", "Ficus pumila", "Unknownia novus"]           # the last one is not in the fake ToL
    rng = np.random.default_rng(5)
    photo_species = np.array([0, 0, 1])
    photo_emb = unit(np.stack([name_vector("Ficus hirta", DIM) + 0.5 * rng.standard_normal(DIM),
                               name_vector("Ficus hirta", DIM) + 0.5 * rng.standard_normal(DIM),
                               name_vector("Ficus pumila", DIM) + 0.5 * rng.standard_normal(DIM)]))
    gallery = Gallery(species, photo_species, photo_emb, ["a.jpg", "b.jpg", "c.jpg"],
                      ["2021-08-30T10:00:00"] * 3, "bioclip-2")
    lib = FakeLibrary(gallery, {"Ficus hirta": "粗叶榕"})
    store = LayerStore(tmp_path / "layers")

    class Job:
        def __init__(self):
            self.stages = []

        def stage(self, key, label, total=None):
            self.stages.append(key)

        def progress(self, done=None, *, inc=0, total=None, message=None):
            pass

        def check(self):
            pass

    job = Job()
    item = store.build_prototype(lib, engine, "云开山 2021", alpha=1.0, threshold=0.5, weight=3.0, job=job)
    assert job.stages == ["prepare", "text", "build"]
    assert item["compatible"] is True and item["n_species"] == 3 and item["n_photos"] == 3
    layer = store.load(item["id"])
    assert layer.species == species and layer.cn == ["粗叶榕", "", ""]
    assert layer.meta["logit_scale"] == engine.logit_scale and layer.meta["alpha"] == 1.0
    np.testing.assert_allclose(np.linalg.norm(layer.W, axis=1), 1.0, atol=1e-2)

    E, encoded = engine.label_matrix(species)
    assert encoded == ["Unknownia novus"]
    sums = np.zeros((3, DIM), np.float32)
    np.add.at(sums, photo_species, photo_emb)
    expected = np.stack([unit(E[:, 0] + unit(sums[0])), unit(E[:, 1] + unit(sums[1])), unit(E[:, 2])])
    np.testing.assert_allclose(layer.W, expected, atol=2e-3)                 # float16 storage
    # a group that looks like the hirta photos is predicted as hirta
    x = unit(photo_emb[:2].mean(0))
    assert layer.predict(x, engine.logit_scale)[0][0] == "Ficus hirta"


def test_names_of_one_species_share_a_row(tmp_path):
    """"Polygonum muricatum" and "Persicaria muricata" in two folders: as two rows neither would reach the threshold."""
    engine = FakeEngine(cache_dir=None, dim=DIM, model_id="bioclip-2")
    species = ["Ficus hirta", "Persicaria muricata", "Polygonum muricatum"]
    look = unit(name_vector("a photo of it", DIM))
    emb = unit(np.stack([name_vector("Ficus hirta", DIM), look, look, look]))
    lib = FakeLibrary(Gallery(species, np.array([0, 1, 2, 2]), emb, list("abcd"), ["2021-08-30T10:00:00"] * 4, "bioclip-2"))
    store = LayerStore(tmp_path / "layers")
    two = store.load(store.build_prototype(lib, engine, "x", threshold=0.98)["id"])
    assert two.species == species and two.predict(look) in ([], [("Polygonum muricatum", pytest.approx(1.0, abs=0.02))])

    class Resolver:
        def canonical_key(self, name):
            return "w:1" if name.endswith(("muricata", "muricatum")) else "n:" + name

        def accepted(self, name):
            return {"name": name}
    lib.resolver = Resolver()
    item = store.build_prototype(lib, engine, "x", threshold=0.98)
    one = store.load(item["id"])
    assert one.species == ["Ficus hirta", "Polygonum muricatum"] and item["n_species"] == 2 and item["n_photos"] == 4
    assert one.predict(look)[0][0] == "Polygonum muricatum"      # the name with more photos


def test_build_prototype_needs_gallery_and_model(tmp_path):
    store = LayerStore(tmp_path / "layers")
    with pytest.raises(BadInput):
        store.build_prototype(FakeLibrary(None), FakeEngine(cache_dir=None), "x")
    with pytest.raises(PbiError) as ei:
        store.build_prototype(FakeLibrary(None), FakeEngine(cache_dir=None, available=False), "x")
    assert ei.value.code == "MODEL_NOT_INSTALLED"
    with pytest.raises(BadInput):
        store.build_prototype(FakeLibrary(None), FakeEngine(cache_dir=None), "x", threshold=0)
    assert store.list() == []
