"""Real BioCLIP worker consistency test (spec §12 test_worker_real).

Needs:  PBI_WORKER_PYTHON  python.exe with torch + open_clip 3.3.0
        PBI_TEST_MODEL_DIR  a model pack, e.g. .devdata/models/bioclip-2 (tools/make_dev_pack.py)
Optional PBI_TEST_PLANT_ID_DATA (default D:/plant-id/data) with
archive_emb.npz / tol_plantae.npz from the old tool, PBI_EXPECT_CUDA=0 to allow a CPU-only worker.
Photos are copied into tmp_path first; the originals are only read.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_worker_protocol import WORKER_DIR, WorkerProc, protocol  # noqa: E402

PY = os.environ.get("PBI_WORKER_PYTHON", "")
MODEL_DIR = os.environ.get("PBI_TEST_MODEL_DIR", "")
DATA = Path(os.environ.get("PBI_TEST_PLANT_ID_DATA", r"D:\plant-id\data"))
N_PHOTOS = 16

pytestmark = [
    pytest.mark.worker,
    pytest.mark.skipif(not (PY and Path(PY).is_file() and MODEL_DIR and Path(MODEL_DIR).is_dir()),
                       reason="needs PBI_WORKER_PYTHON and PBI_TEST_MODEL_DIR"),
]


def _cloud_only(p: str) -> bool:
    try:
        attrs = getattr(os.stat(p), "st_file_attributes", 0)
    except OSError:
        return True
    return bool(attrs & (0x400000 | 0x1000))  # RECALL_ON_DATA_ACCESS | OFFLINE


def _pick_archive_photos(n: int) -> tuple[list[str], np.ndarray]:
    npz = DATA / "archive_emb.npz"
    if not npz.is_file():
        pytest.skip(f"{npz} not found")
    z = np.load(npz, allow_pickle=True)  # local file written by the old tool (object array of paths)
    paths, emb = list(z["paths"]), z["emb"]
    picked: list[int] = []
    step = max(1, len(paths) // (n * 4))
    for i in list(range(0, len(paths), step)) + list(range(len(paths))):
        p = str(paths[i])
        if i in picked or Path(p).suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if os.path.isfile(p) and not _cloud_only(p):
            picked.append(i)
        if len(picked) == n:
            break
    if len(picked) < n:
        pytest.skip("not enough local archive photos")
    return [str(paths[i]) for i in picked], emb[picked].astype(np.float32)


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    src, ref = _pick_archive_photos(N_PHOTOS)
    d = tmp_path_factory.mktemp("photos")
    copies = []
    for i, p in enumerate(src):
        dst = d / f"{i:02d}{Path(p).suffix.lower()}"
        shutil.copyfile(p, dst)          # copy, never move the user's photos
        os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
        copies.append(str(dst))
    return copies, ref


@pytest.fixture(scope="module")
def worker(tmp_path_factory):
    log = tmp_path_factory.mktemp("logs") / "worker.log"
    w = WorkerProc(WORKER_DIR / "run_worker.py", log, python=PY)
    yield w
    try:
        w.call("shutdown", timeout=30)
    finally:
        w.close()


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def test_hello_and_load(worker):
    r, _ = worker.call("hello", timeout=120)
    assert r["ok"], r
    h = r["result"]
    assert h["protocol"] == 1 and h["open_clip"] == "3.3.0"
    if os.environ.get("PBI_EXPECT_CUDA", "1") != "0":
        assert h["cuda"] is True
    r, ev = worker.call("load", {"model_dir": MODEL_DIR, "device": "auto", "precision": "fp16"}, timeout=300)
    assert r["ok"], r
    info = r["result"]
    meta = json.loads((Path(MODEL_DIR) / "model.json").read_text(encoding="utf-8"))
    assert info["model_id"] == meta["id"] and info["dim"] == meta["dim"]
    assert abs(info["logit_scale"] - 100.0) < 1.0
    assert info["n_tol"] == meta["n_plants"]
    r2, _ = worker.call("load", {"model_dir": MODEL_DIR, "device": "auto", "precision": "fp16"})
    assert r2["result"]["cached"] is True


def test_embed_matches_old_pipeline(worker, photos):
    paths, ref = photos
    r, ev = worker.call("embed_images", {"paths": paths, "batch_size": 16}, timeout=300)
    assert r["ok"], r
    assert r["result"]["failed"] == []
    emb = protocol.decode_array(r["result"]["emb"])
    cos = _cos(emb, ref)
    print("cosine vs archive_emb.npz:", np.round(cos, 5).tolist())
    assert cos.min() >= 0.999, cos
    assert ev[-1] == (len(paths), len(paths))


def test_rank_tol_matches_numpy(worker, photos):
    tol_npz = DATA / "tol_plantae.npz"
    if not tol_npz.is_file():
        pytest.skip("tol_plantae.npz not found")
    _, ref = photos
    q = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    r, _ = worker.call("rank_tol", {"q": protocol.encode_array(q), "k": 3}, timeout=120)
    assert r["ok"], r
    z = np.load(tol_npz, allow_pickle=True)
    T = z["emb"]  # [D, N] float32
    logits = 100.0 * (q @ T)
    top1 = logits.argmax(1)
    got = [row[0] for row in r["result"]["idx"]]
    names = z["names"]
    pos = json.loads((Path(MODEL_DIR) / "tol_plants.json").read_text(encoding="utf-8"))["names"]
    assert [pos[i] for i in got] == [str(names[i]) for i in top1]
    lz = np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) + logits.max(1)
    assert np.allclose(r["result"]["log_z"], lz, atol=0.05)
    p = np.array(r["result"]["prob"])
    assert np.all(np.diff(p, axis=1) <= 1e-6) and np.all(p <= 1.0 + 1e-6)


def test_text_embed_close_to_tol_row(worker):
    # (The spec suggests Ficus hirta, but it is not among the TreeOfLife-200M plant names.)
    names = json.loads((Path(MODEL_DIR) / "tol_plants.json").read_text(encoding="utf-8"))["names"]
    probe = [n for n in ("Ficus hirta", "Ficus pumila", "Cymbidium ensifolium", "Lantana camara") if n in names]
    assert probe, "none of the probe species is in the ToL subset"
    idx = [names.index(n) for n in probe]
    r, ev = worker.call("text_embed", {"names": probe + ["Nonexistus plantus"]}, timeout=120)
    assert r["ok"], r
    txt = protocol.decode_array(r["result"]["emb"])
    assert ev[-1] == (len(probe) + 1, len(probe) + 1)
    assert np.allclose(np.linalg.norm(txt, axis=1), 1, atol=1e-4)
    r, _ = worker.call("tol_rows", {"idx": idx})
    rows = protocol.decode_array(r["result"]["rows"])
    c = _cos(txt[:len(probe)], rows)
    print("text_embed vs ToL row cosine:", dict(zip(probe, np.round(c, 4).tolist())))
    assert c.min() > 0.9
    r, _ = worker.call("label_embeddings", {"names": [probe[0], "Nonexistus plantus"], "idx": [idx[0], -1]})
    lab = protocol.decode_array(r["result"]["emb"])
    assert np.allclose(lab[0], rows[0]) and np.allclose(lab[1], txt[-1], atol=1e-5)


def test_fp16_weights_close(tmp_path, photos):
    """weights_dtype=float16 (used automatically for big models on small GPUs) stays within cos 0.999."""
    paths, ref = photos
    w = WorkerProc(WORKER_DIR / "run_worker.py", tmp_path / "worker.log", python=PY)
    try:
        r, _ = w.call("load", {"model_dir": MODEL_DIR, "weights_dtype": "float16"}, timeout=300)
        assert r["ok"], r
        if r["result"]["device"] != "cuda":
            pytest.skip("fp16 weights are only used on CUDA")
        assert r["result"]["weights_dtype"] == "float16"
        r, _ = w.call("embed_images", {"paths": paths[:8]}, timeout=300)
        assert _cos(protocol.decode_array(r["result"]["emb"]), ref[:8]).min() >= 0.999
        assert w.call("text_embed", {"names": ["Ficus pumila"]})[0]["ok"]
    finally:
        w.close()


def test_engine_with_real_worker(tmp_path, photos):
    """BioclipEngine + WorkerClient (the app's own client) on the dev pack: embeddings match the old
    pipeline, the fp16 cache round trip keeps cos >= 0.999 without starting the worker, rank_tol
    agrees with numpy, label_matrix mixes ToL rows and text embeddings, self-test ranks the sample."""
    from florasort.bioclip.engine import BioclipEngine
    from florasort.bioclip.models import ModelManager
    from florasort.bioclip.runtime import RuntimeManager
    from florasort.config import Config
    from florasort.paths import Paths, resource

    paths, ref = photos
    data = Paths.from_root(tmp_path / "data")
    data.ensure()
    config = Config(data.config_file)
    model_dir = Path(MODEL_DIR)
    models = ModelManager(model_dir.parent, resource("models.json"), config, None)   # read-only use
    models.activate(model_dir.name)
    runtime = RuntimeManager(data.runtime, resource("runtime_manifest.json"), config, None, data.logs)
    eng = BioclipEngine(models, runtime, data, config)
    try:
        assert eng.available() == (True, "")
        info = eng.ensure_loaded()
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        assert info["model_id"] == meta["id"] and info["n_tol"] == meta["n_plants"]
        if os.environ.get("PBI_EXPECT_CUDA", "1") != "0":
            assert info["device"] == "cuda"
        fps = [f"realtest{i:012d}" for i in range(len(paths))]
        emb, ok = eng.embed(paths, fps)
        assert ok.all() and _cos(emb, ref).min() >= 0.999
        eng.unload()
        emb2, ok2 = eng.embed(paths, fps)                   # from emb_<model>.sqlite only
        assert ok2.all() and eng.status()["worker"] == "stopped"
        assert _cos(emb2, ref).min() >= 0.999

        q = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        tops, log_z = eng.rank_tol(q, k=3)
        tol = np.load(model_dir / "tol_plants_f16.npy", mmap_mode="r")
        names = json.loads((model_dir / "tol_plants.json").read_text(encoding="utf-8"))["names"]
        logits = 100.0 * (q @ np.asarray(tol, dtype=np.float32))
        assert [t[0][0] for t in tops] == [names[i] for i in logits.argmax(1)]
        assert log_z.shape == (len(paths),)

        assert "Ficusoides pumila" not in names
        E, missing = eng.label_matrix(["Ficus pumila", "Ficusoides pumila", "Nonexistus plantus"],
                                      {"Ficusoides pumila": "Ficus pumila"})      # alias = accepted name
        assert E.shape == (meta["dim"], 3) and missing == ["Nonexistus plantus"]
        row = np.asarray(tol[:, names.index("Ficus pumila")], dtype=np.float32)
        assert np.allclose(E[:, 0], row) and np.allclose(E[:, 1], row)
        assert eng.emb_cache().count("txt:") == 1

        st = eng.self_test()
        assert st["top1"] and st["img_s"] is not None
        print("engine self-test:", st)
    finally:
        eng.shutdown()


def test_oom_halving(tmp_path, photos):
    """Simulated CUDA OOM for batches > 4: the worker halves 16 -> 8 -> 4 and still returns all rows."""
    paths, ref = photos
    w = WorkerProc(WORKER_DIR / "run_worker.py", tmp_path / "worker.log", python=PY,
                   env={"PBI_WORKER_TEST_OOM_ABOVE": "4"})
    try:
        assert w.call("load", {"model_dir": MODEL_DIR}, timeout=300)[0]["ok"]
        r, _ = w.call("embed_images", {"paths": paths[:8], "batch_size": 16}, timeout=300)
        assert r["ok"], r
        assert r["result"]["batch_size"] == 4
        assert _cos(protocol.decode_array(r["result"]["emb"]), ref[:8]).min() >= 0.999
    finally:
        w.close()
    w = WorkerProc(WORKER_DIR / "run_worker.py", tmp_path / "worker2.log", python=PY,
                   env={"PBI_WORKER_TEST_OOM_ABOVE": "0"})
    try:
        assert w.call("load", {"model_dir": MODEL_DIR}, timeout=300)[0]["ok"]
        r, _ = w.call("embed_images", {"paths": paths[:2]}, timeout=300)
        assert r["error"]["code"] == "CUDA_OOM"
    finally:
        w.close()
