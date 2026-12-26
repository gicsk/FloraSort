"""server/api_models.py over HTTP (SPEC 7.9) on a headless app with the real registry. Downloads
and installs are stubbed (no network); runtime tests use the numpy fake worker."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_worker  # noqa: E402

FAKE = HERE / "fake_worker.py"


@pytest.fixture(autouse=True)
def no_worker_env(monkeypatch):
    for k in ("PBI_WORKER_PYTHON", "PBI_WORKER_SCRIPT", "FAKE_WORKER_OPEN_CLIP"):
        monkeypatch.delenv(k, raising=False)


def wait_job(srv, job_id, timeout=60) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st, job = srv.json("GET", f"/api/jobs/{job_id}")
        assert st == 200
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish")


def test_get_models(live_server):
    st, body = live_server.json("GET", "/api/models")
    assert st == 200
    assert set(body) >= {"active", "recommended", "hardware", "runtime", "models", "worker"}
    assert body["active"] is None
    assert [m["id"] for m in body["models"]] == ["bioclip-1", "bioclip-2", "bioclip-2.5"]
    for m in body["models"]:
        assert m["state"] == "not_installed" and m["job_id"] is None and m["installed_at"] is None
        assert {"title", "dim", "download_mb", "disk_mb", "requires", "speed_note", "calibrated", "license",
                "citation"} <= set(m)
    hw = body["hardware"]
    assert "gpus" in hw and hw["disk"]["models_dir"] == str(live_server.ctx.paths.models)
    assert hw["recommend"]["model_id"] == body["recommended"]
    assert body["runtime"]["state"] == "none" and body["runtime"]["job_id"] is None


def test_install_job_flow(live_server, monkeypatch):
    ctx = live_server.ctx
    release = threading.Event()
    calls = []

    def fake_install(model_id, job, keep_raw=False):
        calls.append((model_id, keep_raw))
        job.stage("download", "下载模型文件", total=10)
        release.wait(30)
        fake_worker.make_fake_model_dir(ctx.paths.models / model_id, model_id=model_id, dim=512)
        return {"model_id": model_id}

    monkeypatch.setattr(ctx.models, "install", fake_install)
    st, body = live_server.json("POST", "/api/models/bioclip-1/install", {"keep_raw": True})
    assert st == 202 and body["job_id"]
    job_id = body["job_id"]
    st, again = live_server.json("POST", "/api/models/bioclip-1/install", {})
    assert st == 202 and again["job_id"] == job_id                   # no second job
    st, models = live_server.json("GET", "/api/models")
    m1 = next(m for m in models["models"] if m["id"] == "bioclip-1")
    assert m1["state"] == "installing" and m1["job_id"] == job_id
    st, err = live_server.json("DELETE", "/api/models/bioclip-1")
    assert st == 409 and err["error"]["code"] == "CONFLICT"
    release.set()
    job = wait_job(live_server, job_id)
    assert job["state"] == "done" and job["lane"] == "download" and job["meta"]["model_id"] == "bioclip-1"
    assert calls == [("bioclip-1", True)]

    st, err = live_server.json("POST", "/api/models/bioclip-1/install", {})
    assert st == 409                                                  # already installed
    st, models = live_server.json("GET", "/api/models")
    m1 = next(m for m in models["models"] if m["id"] == "bioclip-1")
    assert m1["state"] == "installed" and m1["installed_at"]


def test_unknown_and_invalid_ids(live_server):
    for method, path in (("POST", "/api/models/nope/install"), ("POST", "/api/models/nope/activate"),
                         ("DELETE", "/api/models/nope")):
        st, err = live_server.json(method, path, {})
        assert st == 404 and err["error"]["code"] == "NOT_FOUND", (method, path, err)


def test_activate_and_delete(live_server):
    ctx = live_server.ctx
    st, err = live_server.json("POST", "/api/models/bioclip-2/activate", {})
    assert st == 412 and err["error"]["code"] == "MODEL_NOT_INSTALLED"
    for mid in ("bioclip-1", "bioclip-2"):
        fake_worker.make_fake_model_dir(ctx.paths.models / mid, model_id=mid)
    st, body = live_server.json("POST", "/api/models/bioclip-1/activate", {})
    assert st == 200 and body == {}
    st, models = live_server.json("GET", "/api/models")
    assert models["active"] == "bioclip-1"
    assert [m["id"] for m in models["models"] if m["active"]] == ["bioclip-1"]
    st, body = live_server.json("DELETE", "/api/models/bioclip-1")
    assert st == 200 and not (ctx.paths.models / "bioclip-1").exists()
    st, models = live_server.json("GET", "/api/models")
    assert models["active"] == "bioclip-2"
    st, err = live_server.json("DELETE", "/api/models/bioclip-1")
    assert st == 404


def test_runtime_status_and_use_python(live_server, monkeypatch, tmp_path):
    ctx = live_server.ctx
    st, rt = live_server.json("GET", "/api/runtime")
    assert st == 200 and rt["state"] == "none" and rt["source"] is None and rt["python"] is None
    st, err = live_server.json("POST", "/api/runtime/use-python", {"python_exe": str(tmp_path / "no" / "python.exe")})
    assert st == 400 and err["error"]["code"] == "BAD_INPUT" and "找不到" in err["error"]["message"]
    st, err = live_server.json("POST", "/api/runtime/use-python", {"python_exe": 5})
    assert st == 400

    # a Python whose worker has no open_clip 3.x is refused with the reason
    import florasort.paths as paths_mod
    monkeypatch.setattr(paths_mod, "worker_script", lambda: FAKE)
    st, err = live_server.json("POST", "/api/runtime/use-python", {"python_exe": sys.executable})
    assert st == 400 and "open_clip" in err["error"]["message"]
    assert ctx.config.get("bioclip.python_exe") is None

    monkeypatch.setenv("FAKE_WORKER_OPEN_CLIP", "3.3.0")
    st, rt = live_server.json("POST", "/api/runtime/use-python", {"python_exe": f'"{sys.executable}"'})
    assert st == 200, rt
    assert rt["state"] == "ready" and rt["source"] == "config" and rt["python"] == sys.executable
    assert rt["open_clip"] == "3.3.0" and rt["torch"] == "0.0.0+fake"
    assert ctx.config.get("bioclip.python_exe") == sys.executable

    st, rt = live_server.json("POST", "/api/runtime/use-python", {"python_exe": None})
    assert st == 200 and rt["state"] == "none" and ctx.config.get("bioclip.python_exe") is None


def test_runtime_use_python_without_torch(live_server):
    import importlib.util
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is importable here")
    st, err = live_server.json("POST", "/api/runtime/use-python", {"python_exe": sys.executable})
    assert st == 400 and "缺少" in err["error"]["message"]


def test_runtime_test_job(live_server, monkeypatch):
    st, err = live_server.json("POST", "/api/runtime/test", {})
    assert st == 412 and err["error"]["code"] == "WORKER_NOT_INSTALLED"
    monkeypatch.setenv("PBI_WORKER_PYTHON", sys.executable)
    monkeypatch.setenv("PBI_WORKER_SCRIPT", str(FAKE))
    st, body = live_server.json("POST", "/api/runtime/test", {})
    assert st == 202
    job = wait_job(live_server, body["job_id"])
    assert job["state"] == "done", job
    res = job["result"]
    assert res["device"] == "cpu" and res["model_id"] is None and res["top1"] is None and res["note"]

    fake_worker.make_fake_model_dir(live_server.ctx.paths.models / "bioclip-2", model_id="bioclip-2")
    st, body = live_server.json("POST", "/api/runtime/test", {})
    job = wait_job(live_server, body["job_id"])
    assert job["state"] == "done", job
    res = job["result"]
    assert res["model_id"] == "bioclip-2" and res["top1"] and res["load_s"] is not None and res["img_s"] is not None
    assert job["lane"] == "compute"
    st, models = live_server.json("GET", "/api/models")
    assert models["worker"]["worker"] == "ready" and models["worker"]["model_id"] == "bioclip-2"
    # deleting the loaded model stops the worker first
    st, _ = live_server.json("DELETE", "/api/models/bioclip-2")
    assert st == 200
    st, models = live_server.json("GET", "/api/models")
    assert models["worker"]["worker"] == "stopped"


def test_runtime_install_and_delete(live_server, monkeypatch):
    ctx = live_server.ctx
    st, err = live_server.json("POST", "/api/runtime/install", {"variant": "rocm"})
    assert st == 400
    seen = []
    monkeypatch.setattr(ctx.runtime, "install", lambda variant, job: seen.append(variant) or {"variant": variant})
    st, body = live_server.json("POST", "/api/runtime/install", {"variant": "cpu"})
    assert st == 202
    job = wait_job(live_server, body["job_id"])
    assert job["state"] == "done" and job["lane"] == "download" and seen == ["cpu"]
    st, body = live_server.json("POST", "/api/runtime/install", {})
    job = wait_job(live_server, body["job_id"])
    assert seen[-1] in ("cu128", "cpu") and job["meta"]["variant"] == seen[-1]
    st, body = live_server.json("DELETE", "/api/runtime")
    assert st == 200 and body == {}
