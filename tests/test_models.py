"""bioclip.models.ModelManager (SPEC 4.7 / 5.4 / 8.4): install from a tiny fake registry served by
a local Range server (endpoint fallback, plant subset, model.json, folder swap, auto-activate,
self-test hook), resume after cancel, keep_raw, verify, remove, id validation. No network."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_worker  # noqa: E402
from range_server import RangeServer  # noqa: E402

from florasort.bioclip import download as dl  # noqa: E402
from florasort.bioclip import models as models_mod  # noqa: E402
from florasort.bioclip.models import ModelManager  # noqa: E402
from florasort.config import Config  # noqa: E402
from florasort.errors import PbiError  # noqa: E402
from florasort.jobs import JobManager  # noqa: E402

D = 8
ITEMS = [
    [["Plantae", "T", "M", "R", "Moraceae", "Ficus", "hirta"], "Hairy fig"],
    [["Animalia", "C", "A", "P", "Paridae", "Parus", "major"], ""],
    [["Plantae", "T", "L", "A", "Orchidaceae", "Cymbidium", "ensifolium"], ""],
    [["Plantae", "T", "M", "L", "Verbenaceae", "Lantana", "camara"], ""],
]
N_PLANTS = 3


def _npy_bytes(arr: np.ndarray) -> bytes:
    import io
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _spec(name: str, data: bytes) -> dict:
    return {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture(scope="module")
def payload():
    cfg = json.dumps({"model_cfg": {"embed_dim": D}}).encode()
    weights = b"W" * 300_000
    npy = _npy_bytes(np.random.default_rng(1).standard_normal((D, len(ITEMS))).astype(np.float32))
    names = json.dumps(ITEMS).encode()
    files = {"org/tiny/resolve/rev1/open_clip_config.json": cfg,
             "org/tiny/resolve/rev1/open_clip_model.safetensors": weights,
             "datasets/org/tol/resolve/rev2/embeddings/txt_emb_tiny.npy": npy,
             "datasets/org/tol/resolve/rev2/embeddings/txt_emb_tiny.json": names}
    entry = {"id": "tiny", "title": "Tiny（测试）", "short_title": "Tiny", "dim": D, "preprocess": "tol_resize",
             "repo": "org/tiny", "revision": "rev1", "weights": "open_clip_model.safetensors",
             "files": [_spec("open_clip_config.json", cfg), _spec("open_clip_model.safetensors", weights)],
             "tol": {"repo": "org/tol", "revision": "rev2",
                     "npy": _spec("embeddings/txt_emb_tiny.npy", npy),
                     "json": _spec("embeddings/txt_emb_tiny.json", names)},
             "n_plants": N_PLANTS, "install_peak_mb": 1,
             "fusion": {"open_s0": 0.9, "open_w": 30.0, "checklist_s0": 0.7, "checklist_w": 4.0, "calibrated": True}}
    return files, entry


@pytest.fixture(scope="module")
def srv(payload):
    s = RangeServer(payload[0]).start()
    yield s
    s.stop()


@pytest.fixture
def mm(tmp_path, srv, payload):
    srv.log.clear()
    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({"schema": 1, "default_model": "tiny", "models": [payload[1]]}, ensure_ascii=False),
                   encoding="utf-8")
    config = Config(tmp_path / "config.json")
    config.update({"network": {"hf_endpoints": [srv.base("missing"), srv.base("ok")]}})
    return ModelManager(tmp_path / "models", reg, config, session_factory=None)


@pytest.fixture
def jobs():
    j = JobManager()
    yield j
    j.cancel_all()


def run_install(jobs, mm, model_id="tiny", **kw):
    job = jobs.submit("model_install", lambda job: mm.install(model_id, job, **kw), lane="download",
                      meta={"model_id": model_id})
    assert job.wait(60)
    return job


def test_install_end_to_end(mm, jobs, srv):
    seen = {}
    mm.verifier = lambda mid, job: seen.setdefault("mid", mid) and {"device": "cpu", "top1": "Ficus hirta"}
    assert mm.state("tiny") == "not_installed" and mm.active() is None
    job = run_install(jobs, mm)
    assert job.state == "done", job.to_dict()
    res = job.result
    assert res["n_plants"] == N_PLANTS and res["dim"] == D and res["self_test"]["device"] == "cpu"
    assert seen["mid"] == "tiny"

    d = mm.model_dir("tiny")
    assert sorted(p.name for p in d.iterdir()) == ["model.json", "open_clip_config.json",
                                                    "open_clip_model.safetensors", "tol_plants.json",
                                                    "tol_plants_f16.npy"]
    assert not (mm.models_dir / ".partial" / "tiny").exists()
    man = mm.manifest("tiny")
    assert man["id"] == "tiny" and man["n_plants"] == N_PLANTS and man["installed_at"] and man["app_version"]
    tolmeta = json.loads((d / "tol_plants.json").read_text(encoding="utf-8"))
    assert tolmeta["names"] == ["Ficus hirta", "Cymbidium ensifolium", "Lantana camara"]
    assert tolmeta["source_file"] == "embeddings/txt_emb_tiny.npy" and tolmeta["source_revision"] == "rev2"
    assert np.load(d / "tol_plants_f16.npy").shape == (D, N_PLANTS)

    assert mm.is_installed("tiny") and mm.installed() == ["tiny"] and mm.state("tiny") == "installed"
    assert mm.active() == "tiny" and mm.config.get("bioclip.active_model") == "tiny"
    item = mm.list()[0]
    assert item["state"] == "installed" and item["active"] is True and item["installed_at"] == man["installed_at"]
    assert mm.verify("tiny", deep=True) == {"model_id": "tiny", "ok": True, "problems": []}
    gp = mm.gallery_params("tiny")
    assert (gp.open_s0, gp.open_w, gp.calibrated) == (0.9, 30.0, True)

    # dead first endpoint was tried, the second one served everything
    assert srv.requests("missing") and all(r[0] in ("missing", "ok") for r in srv.requests())
    stages = [s["key"] for s in job.to_dict()["stages"]]
    assert stages[:3] == ["download", "subset", "finish"] and "verify" in stages


def test_install_cancel_then_resume(mm, jobs, srv, monkeypatch):
    monkeypatch.setattr(dl, "CHUNK", 4096)
    calls = {"n": 0}
    real_download = dl.download

    def slow_download(urls, dest, **kw):
        job = kw["job"]
        if dest.name == "open_clip_model.safetensors" and calls["n"] == 0:
            calls["n"] += 1
            jobs.cancel(job.id)                       # cancel while downloading the weights
        return real_download(urls, dest, **kw)

    monkeypatch.setattr(models_mod.dl, "download", slow_download)
    job = run_install(jobs, mm)
    assert job.state == "cancelled"
    assert mm.state("tiny") == "partial" and not mm.is_installed("tiny")
    assert mm.list()[0]["state"] == "partial"
    srv.log.clear()
    job = run_install(jobs, mm)
    assert job.state == "done", job.to_dict()
    names = [r[1].rsplit("/", 1)[-1] for r in srv.requests("ok")]
    assert "open_clip_config.json" not in names          # finished files are not fetched again


def test_keep_raw_and_reinstall(mm, jobs):
    assert run_install(jobs, mm, keep_raw=True).state == "done"
    raw = mm.model_dir("tiny") / "raw"
    assert (raw / "txt_emb_tiny.npy").is_file() and (raw / "txt_emb_tiny.json").is_file()
    assert mm.is_installed("tiny")
    assert run_install(jobs, mm).state == "done"          # reinstall swaps the folder
    assert not (mm.model_dir("tiny") / "raw").exists()


def test_self_test_skipped_without_runtime(mm, jobs):
    def no_runtime(mid, job):
        raise PbiError("还没有安装 BioCLIP 运行环境", code="WORKER_NOT_INSTALLED")

    mm.verifier = no_runtime
    job = run_install(jobs, mm)
    assert job.state == "done" and job.result["self_test"]["ok"] is None
    assert any("跳过" in w for w in job.to_dict()["warnings"])


def test_checksum_failure_reports_error(mm, jobs, payload, tmp_path):
    entry = json.loads(json.dumps(payload[1]))
    entry["files"][1]["sha256"] = "0" * 64
    mm.registry_path.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    mm._data = None
    job = run_install(jobs, mm)
    assert job.state == "error" and job.to_dict()["error"]["code"] == "CHECKSUM"
    assert not mm.is_installed("tiny")


def test_disk_full(mm, jobs, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(models_mod.shutil, "disk_usage", lambda p: Usage(10**9, 10**9, 1024))
    job = run_install(jobs, mm)
    assert job.state == "error" and job.to_dict()["error"]["code"] == "DISK_FULL"


def test_activate_remove_and_ids(mm, jobs, tmp_path):
    with pytest.raises(PbiError) as ei:
        mm.activate("tiny")
    assert ei.value.code == "MODEL_NOT_INSTALLED"
    for bad in ("../x", "a\\b", "", ".hidden", "x" * 80):
        with pytest.raises(PbiError) as ei:
            mm.model_dir(bad)
        assert ei.value.code == "NOT_FOUND"
    with pytest.raises(PbiError) as ei:
        mm.remove("nothing-here")
    assert ei.value.code == "NOT_FOUND"
    with pytest.raises(PbiError) as ei:
        mm.entry("unknown")
    assert ei.value.code == "NOT_FOUND"

    # an unregistered pack with a valid model.json is listed too
    fake_worker.make_fake_model_dir(mm.models_dir / "fake-bioclip")
    assert mm.installed() == ["fake-bioclip"] and mm.active() == "fake-bioclip"
    assert [m["id"] for m in mm.list()] == ["tiny", "fake-bioclip"]
    assert run_install(jobs, mm).state == "done"
    assert mm.active() == "fake-bioclip"                  # an installed active model is kept
    mm.activate("tiny")
    assert mm.active() == "tiny"
    mm.remove("tiny")
    assert not mm.model_dir("tiny").exists() and mm.active() == "fake-bioclip"
    assert mm.config.get("bioclip.active_model") == "fake-bioclip"
    assert not [p for p in mm.models_dir.iterdir() if p.name.startswith(".trash")]


def test_verify_detects_problems(mm, jobs):
    assert run_install(jobs, mm).state == "done"
    d = mm.model_dir("tiny")
    (d / "open_clip_model.safetensors").write_bytes(b"short")
    js = json.loads((d / "tol_plants.json").read_text(encoding="utf-8"))
    js["names"] = js["names"][:-1]
    (d / "tol_plants.json").write_text(json.dumps(js), encoding="utf-8")
    v = mm.verify("tiny")
    assert v["ok"] is False and len(v["problems"]) == 2


def test_real_registry_urls(tmp_path):
    """The shipped registry builds hf-mirror first, then huggingface.co, for model and dataset files."""
    from florasort.paths import resource
    config = Config(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models", resource("models.json"), config, None)
    ids = [m["id"] for m in mm.registry()]
    assert ids == ["bioclip-1", "bioclip-2", "bioclip-2.5"] and mm.default_model() == "bioclip-2"
    files = mm._files(mm.entry("bioclip-2"))
    assert [f["dest"] for f in files] == ["open_clip_config.json", "open_clip_model.safetensors",
                                          "raw/txt_emb_bioclip-2.npy", "raw/txt_emb_bioclip-2.json"]
    assert files[0]["urls"][0].startswith("https://hf-mirror.com/imageomics/bioclip-2/resolve/2957b322")
    assert files[0]["urls"][1].startswith("https://huggingface.co/")
    assert files[2]["urls"][0].startswith("https://hf-mirror.com/datasets/imageomics/TreeOfLife-200M/resolve/")
    assert all(f["size"] and len(f["sha256"]) == 64 for f in files)
    assert mm.gallery_params("bioclip-2").calibrated is True
    assert mm.gallery_params("bioclip-1").calibrated is False
    g25 = mm.gallery_params("bioclip-2.5")
    assert g25.calibrated is True and g25.checklist_temperature > 1.5 and g25.conf_checklist_high == 0.99


def test_registry_calibration_wins_over_an_installed_packs_copy(mm, jobs):
    """A pack keeps the fusion block of the day it was installed; a newer registry must win."""
    assert run_install(jobs, mm).state == "done"
    man_path = mm.model_dir("tiny") / "model.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["fusion"] = {"open_s0": 0.1, "calibrated": False}          # stale copy
    man_path.write_text(json.dumps(man), encoding="utf-8")
    gp = mm.gallery_params("tiny")
    assert (gp.open_s0, gp.calibrated) == (0.9, True)                # from the registry
    # a pack the registry does not know still uses its own block
    other = mm.models_dir / "custom"
    other.mkdir()
    (other / "model.json").write_text(json.dumps({"id": "custom", "fusion": {"open_s0": 0.7, "calibrated": False}}),
                                      encoding="utf-8")
    assert mm.gallery_params("custom").open_s0 == 0.7
