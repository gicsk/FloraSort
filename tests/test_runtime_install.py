"""Real managed runtime install, CPU variant, into tmp_path (SPEC 8.5 / 13.3).

Downloads uv (~15 MB), CPython 3.12 (~25 MB), torch+torchvision CPU (~120 MB) and open_clip_torch
with its dependencies from the configured mirrors. Opt-in: needs PBI_RUN_RUNTIME_INSTALL=1 (and the
`network` marker's PBI_RUN_NETWORK=1). With PBI_TEST_MODEL_DIR set, the new runtime also loads the
model pack on the CPU and embeds one generated image. The install folder is deleted afterwards.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from florasort.bioclip.runtime import RuntimeManager
from florasort.config import Config
from florasort.jobs import JobManager
from florasort.paths import resource

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("PBI_RUN_RUNTIME_INSTALL") != "1", reason="needs PBI_RUN_RUNTIME_INSTALL=1"),
]


def test_managed_cpu_install(tmp_path, monkeypatch):
    monkeypatch.delenv("PBI_WORKER_PYTHON", raising=False)
    root = tmp_path / "data"
    config = Config(root / "config.json")
    rm = RuntimeManager(root / "runtime", resource("runtime_manifest.json"), config, None, root / "logs")
    jobs = JobManager()
    t0 = time.monotonic()
    try:
        job = jobs.submit("runtime_install", lambda job: rm.install("cpu", job), lane="download")
        finished = job.wait(3600)
        d = job.to_dict()
        print("install took %.0f s; stages:" % (time.monotonic() - t0),
              [(s["key"], s["done"], s["total"]) for s in d["stages"]])
        print("warnings:", d["warnings"])
        if d["state"] != "done":
            print(rm.install_log.read_text(encoding="utf-8", errors="replace")[-4000:])
        assert finished and d["state"] == "done", d["error"]
        res = d["result"]
        assert res["variant"] == "cpu" and res["torch"].endswith("+cpu") and res["open_clip"] == "3.3.0"
        assert res["python"].startswith("3.12.") and res["worker_protocol"] == 1

        info = json.loads((rm.runtime_dir / "runtime.json").read_text(encoding="utf-8"))
        assert info["variant"] == "cpu" and Path(info["worker_copy"]).is_file()
        assert not (rm.runtime_dir / "downloads").exists()
        assert rm.uv_exe.is_file() and rm.venv_python.is_file()
        exe, src = rm.python_exe()
        assert (exe, src) == (rm.venv_python, "managed")
        st = rm.status()
        assert st["state"] == "ready" and st["variant"] == "cpu" and st["managed"] is True
        assert rm.probe(str(rm.venv_python))["torch"].endswith("+cpu")

        # a second run skips every finished step
        t1 = time.monotonic()
        job2 = jobs.submit("runtime_install", lambda job: rm.install("cpu", job), lane="download")
        assert job2.wait(900) and job2.state == "done", job2.to_dict()["error"]
        log = rm.install_log.read_text(encoding="utf-8", errors="replace")
        assert "uv present" in log and "python present" in log and "venv present" in log and "packages present" in log
        print("re-run took %.0f s" % (time.monotonic() - t1))

        model_dir = os.environ.get("PBI_TEST_MODEL_DIR", "")
        if model_dir and Path(model_dir).is_dir():
            _embed_one_on_cpu(rm, Path(model_dir), tmp_path)
    finally:
        jobs.cancel_all()
        shutil.rmtree(root / "runtime", ignore_errors=True)


def _embed_one_on_cpu(rm: RuntimeManager, model_dir: Path, tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    from florasort.bioclip.client import WorkerClient, decode_array
    from florasort.paths import worker_script

    img = tmp_path / "green.jpg"
    Image.new("RGB", (320, 240), (40, 150, 40)).save(img, "JPEG")
    c = WorkerClient(rm.venv_python, worker_script(), rm.logs_dir / "worker.log", tmp_path)
    try:
        hello = c.start(timeout=300)
        assert hello["torch"].endswith("+cpu") and hello["cuda"] is False
        info = c.call("load", {"model_dir": str(model_dir), "device": "cpu"}, timeout=900)
        assert info["device"] == "cpu" and info["dim"] == 768
        res = c.call("embed_images", {"paths": [str(img)]}, timeout=600)
        emb = decode_array(res["emb"])
        assert res["failed"] == [] and abs(float(np.linalg.norm(emb[0])) - 1) < 1e-3
        print("cpu load_s:", info["load_s"])
    finally:
        c.stop()
