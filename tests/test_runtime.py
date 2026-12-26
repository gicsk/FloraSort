"""bioclip.runtime.RuntimeManager (SPEC 4.8 / 5.4 / 8.5) without network: index parsing, wheel
picking, python source precedence, status, probe, uninstall, worker copy, pinned download URLs,
uv extraction, command cancellation. The real managed install is in test_runtime_install.py."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from florasort.bioclip import runtime as rt_mod
from florasort.bioclip.runtime import (RuntimeManager, _Install, parse_links, pick_torch_pair, pick_uv_wheel,
                                          variant_of)
from florasort.config import Config
from florasort.errors import Cancelled, PbiError
from florasort.paths import resource

# a real uv.exe to pack into a test wheel: PBI_TEST_UV, uv's default install folder, or PATH
UV_EXE = Path(os.environ.get("PBI_TEST_UV") or (Path.home() / ".local" / "bin" / "uv.exe"))
if not UV_EXE.is_file() and shutil.which("uv.exe"):
    UV_EXE = Path(shutil.which("uv.exe"))


class Job:
    def __init__(self):
        self.cancel_requested = False
        self.warnings, self.stages = [], []

    def plan(self, stages):
        pass

    def stage(self, key, label, total=None):
        self.stages.append(key)

    def progress(self, *a, **k):
        pass

    def warn(self, msg):
        self.warnings.append(msg)

    def check(self):
        if self.cancel_requested:
            raise Cancelled()


@pytest.fixture
def rm(tmp_path, monkeypatch):
    monkeypatch.delenv("PBI_WORKER_PYTHON", raising=False)
    config = Config(tmp_path / "config.json")
    return RuntimeManager(tmp_path / "runtime", resource("runtime_manifest.json"), config, None, tmp_path / "logs")


# ------------------------------------------------------------------------------- index parsing
ALIYUN_PAGE = """<html><body>
<a href="torch-2.11.0&#43;cu128-cp312-cp312-win_amd64.whl">torch-2.11.0+cu128-cp312-cp312-win_amd64.whl</a>
<a href="torch-2.12.0&#43;cu128-cp312-cp312-win_amd64.whl">x</a>
<a href="torch-2.11.0&#43;cu128-cp311-cp311-win_amd64.whl">x</a>
<a href="torchvision-0.26.0&#43;cu128-cp312-cp312-win_amd64.whl">x</a>
<a href="torchvision-0.27.0&#43;cu128-cp312-cp312-win_amd64.whl">x</a>
<a href="torch-2.11.0&#43;cu128-cp312-cp312-manylinux_2_28_x86_64.whl">x</a>
<a href="../">parent</a> <a href="filelock/">filelock</a>
</body></html>"""
PYTORCH_PAGE = """<a href="/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl#sha256=7C78215C3AF4F62E63F2B2E360F1722FC719B0853C7AC22666483D9810613A4C" data-requires-python="&gt;=3.10">t</a>"""


def test_parse_links_unescapes_and_quotes():
    files = parse_links(ALIYUN_PAGE, "https://mirrors.aliyun.com/pytorch-wheels/cu128/")
    assert files[0]["file"] == "torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"
    assert files[0]["url"] == "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl"
    assert all(f["sha256"] is None for f in files) and len(files) == 6
    f = parse_links(PYTORCH_PAGE, "https://download.pytorch.org/whl/cu128/torch/")[0]
    assert f["file"] == "torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"
    assert f["url"] == "https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl"
    assert f["sha256"] == "7c78215c3af4f62e63f2b2e360f1722fc719b0853c7ac22666483d9810613a4c"


def test_pick_torch_pair_prefers_tested_minor():
    files = parse_links(ALIYUN_PAGE, "https://m/cu128/")
    torch, vision = pick_torch_pair(files, "cu128")
    assert torch["file"].startswith("torch-2.11.0+cu128-cp312") and vision["file"].startswith("torchvision-0.26.0")
    no_211 = [f for f in files if "2.11.0" not in f["file"]]
    torch, vision = pick_torch_pair(no_211, "cu128")       # falls back to the newest with a matching vision
    assert torch["file"].startswith("torch-2.12.0") and vision["file"].startswith("torchvision-0.27.0")
    assert pick_torch_pair([f for f in files if "vision" not in f["file"]], "cu128") is None
    assert pick_torch_pair(files, "cpu") is None


def test_pick_uv_wheel():
    files = [{"file": "uv-0.13.9-py3-none-win_amd64.whl"}, {"file": "uv-0.13.10-py3-none-win_amd64.whl"},
             {"file": "uv-0.14.0-py3-none-win_amd64.whl", "yanked": True},
             {"file": "uv-0.15.0rc1-py3-none-win_amd64.whl"}, {"file": "uv-0.16.0-py3-none-win_arm64.whl"},
             {"file": "uv-0.16.0.tar.gz"}]
    assert pick_uv_wheel(files)["file"] == "uv-0.13.10-py3-none-win_amd64.whl"
    assert pick_uv_wheel([]) is None


def test_variant_of():
    assert variant_of("2.11.0+cu128") == "cu128" and variant_of("2.11.0+cpu") == "cpu"
    assert variant_of("2.11.0") is None and variant_of(None) is None


def test_shipped_manifest_is_pinned(rm):
    man = rm.manifest()
    assert man["python"] == "3.12" and man["uv"]["file"].startswith("uv-") and len(man["uv"]["sha256"]) == 64
    for v in ("cu128", "cpu"):
        wheels = man["wheels"][v]
        assert [w["file"].split("-")[0] for w in wheels] == ["torch", "torchvision"]
        assert all(w["size"] > 0 and len(w["sha256"]) == 64 and f"+{v}-cp312-cp312-win_amd64" in w["file"]
                   for w in wheels)
        assert man["wheel_mirrors"][v][0].startswith("https://mirrors.aliyun.com/")
    assert "numpy<2" in man["worker_requirements"] and "open_clip_torch==3.3.0" in man["worker_requirements"]


def test_manifest_defaults_without_file(tmp_path):
    rm = RuntimeManager(tmp_path / "rt", tmp_path / "missing.json", Config(tmp_path / "c.json"), None, tmp_path)
    assert rm.manifest()["wheels"] == {"cu128": [], "cpu": []}
    assert rm.manifest()["wheel_mirrors"]["cpu"]


# ------------------------------------------------------------------------------- sources / status
def _fake_managed(rm: RuntimeManager, info: dict | None = None) -> None:
    rm.venv_python.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sys.executable, rm.venv_python)
    (rm.runtime_dir / "runtime.json").write_text(json.dumps(info or {
        "variant": "cpu", "python": "3.12.12", "torch": "2.11.0+cpu", "open_clip": "3.3.0",
        "installed_at": "2026-11-18T12:00:00", "worker_protocol": 1}), encoding="utf-8")


def test_python_source_precedence(rm, monkeypatch, tmp_path):
    assert rm.python_exe() == (None, "")
    st = rm.status()
    assert st["state"] == "none" and st["source"] is None and st["managed"] is False

    _fake_managed(rm)
    exe, src = rm.python_exe()
    assert src == "managed" and exe == rm.venv_python
    st = rm.status()
    assert (st["state"], st["variant"], st["torch"], st["managed"]) == ("ready", "cpu", "2.11.0+cpu", True)

    rm.config.update({"bioclip": {"python_exe": sys.executable}})
    assert rm.python_exe() == (Path(sys.executable), "config")

    monkeypatch.setenv("PBI_WORKER_PYTHON", str(tmp_path / "nope.exe"))
    assert rm.python_exe()[1] == "env"
    st = rm.status()
    assert st["state"] == "error" and "PBI_WORKER_PYTHON" in st["error"]

    monkeypatch.delenv("PBI_WORKER_PYTHON")
    rm.mark_error(Path(sys.executable), "worker 启动失败")
    assert rm.status()["state"] == "error"
    rm.mark_ok(Path(sys.executable), {"python": "3.12.0", "torch": "2.11.0+cu128", "cuda": True,
                                     "device_name": "GPU", "open_clip": "3.3.0"})
    st = rm.status()
    assert st["state"] == "ready" and st["variant"] == "cu128" and st["device_name"] == "GPU"


def test_managed_needs_runtime_json(rm):
    rm.venv_python.parent.mkdir(parents=True)
    shutil.copyfile(sys.executable, rm.venv_python)
    assert rm.python_exe() == (None, "")             # half-installed venv is not used


def test_exe_path_validation(rm, tmp_path):
    for bad, msg in (("", "路径"), ("python.exe", "完整路径"), (str(tmp_path / "x.exe"), "找不到"),
                     (str(Path(__file__)), "python.exe")):
        with pytest.raises(PbiError) as ei:
            rm._exe_path(bad)
        assert ei.value.code == "BAD_INPUT" and msg in ei.value.message, (bad, ei.value.message)
    venv = tmp_path / "venv"
    (venv / "Scripts").mkdir(parents=True)
    shutil.copyfile(sys.executable, venv / "Scripts" / "python.exe")
    assert rm._exe_path(f'  "{venv}" ') == venv / "Scripts" / "python.exe"     # a folder is accepted


def test_probe(rm):
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is importable here")
    with pytest.raises(PbiError) as ei:
        rm.probe(sys.executable)
    assert ei.value.code == "BAD_INPUT" and "torch" in ei.value.message


def test_uninstall_keeps_uv_and_python(rm):
    _fake_managed(rm)
    for d in ("uv", "python/cpython-3.12.12", "downloads", "uv-cache", "pbi_worker"):
        (rm.runtime_dir / d).mkdir(parents=True, exist_ok=True)
        (rm.runtime_dir / d / "f.txt").write_text("x", encoding="utf-8")
    rm.uninstall()
    left = sorted(p.name for p in rm.runtime_dir.iterdir())
    assert left == ["python", "uv"] and rm.python_exe() == (None, "")
    rm.uninstall()                                    # idempotent


def test_copy_worker(rm):
    inst = _Install(rm, "cpu", Job())
    target = inst.copy_worker()
    dst = rm.runtime_dir / "pbi_worker"
    assert target == str(dst / "run_worker.py") and (dst / "protocol.py").is_file()
    assert not list(dst.rglob("__pycache__")) and not list(dst.rglob("*.pyc"))


# ------------------------------------------------------------------------------- installer steps
def test_download_wheels_uses_pins_and_mirror_order(rm, monkeypatch):
    seen = []

    def fake_download(urls, dest, *, size, sha256, job=None, session=None, progress=None, label=None, **kw):
        seen.append((urls, dest.name, size, sha256))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
        return dest

    monkeypatch.setattr(rt_mod.dl, "download", fake_download)
    inst = _Install(rm, "cu128", Job())
    paths = inst.download_wheels()
    man = rm.manifest()
    assert [p.name for p in paths] == [w["file"] for w in man["wheels"]["cu128"]]
    urls, name, size, sha = seen[0]
    assert urls[0] == "https://mirrors.aliyun.com/pytorch-wheels/cu128/" + name.replace("+", "%2B")
    assert urls[-1].startswith("https://download.pytorch.org/whl/cu128/")
    assert size == man["wheels"]["cu128"][0]["size"] and sha == man["wheels"]["cu128"][0]["sha256"]


@pytest.mark.skipif(not UV_EXE.is_file(), reason="needs a local uv.exe")
def test_ensure_uv_from_pinned_wheel(rm, monkeypatch, tmp_path):
    wheel = tmp_path / "uv-0.13.9-py3-none-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.write(UV_EXE, "uv-0.13.9.data/scripts/uv.exe")
        z.writestr("uv-0.13.9.dist-info/METADATA", "Name: uv\n")
    seen = []

    def fake_download(urls, dest, **kw):
        seen.append((urls, kw.get("sha256")))
        return wheel

    monkeypatch.setattr(rt_mod.dl, "download", fake_download)
    uv = _Install(rm, "cpu", Job()).ensure_uv()
    assert uv == rm.uv_exe and uv.is_file()
    urls, sha = seen[0]
    assert urls[0].startswith("https://mirrors.aliyun.com/pypi/packages/") and sha == rm.manifest()["uv"]["sha256"]
    assert _Install(rm, "cpu", Job()).ensure_uv() == uv and len(seen) == 1     # present: not downloaded again


def test_broken_uv_wheel_is_deleted(rm, tmp_path):
    bad = tmp_path / "uv.whl"
    bad.write_bytes(b"not a zip")
    with pytest.raises(PbiError) as ei:
        _Install(rm, "cpu", Job())._extract_uv(bad, rm.uv_exe)
    assert ei.value.code == "CHECKSUM" and not bad.exists()


def test_run_cmd_cancel_and_failure(rm):
    job = Job()
    inst = _Install(rm, "cpu", job)
    threading.Timer(0.5, lambda: setattr(job, "cancel_requested", True)).start()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        inst.run_cmd([sys.executable, "-c", "import time; time.sleep(60)"], "测试命令")
    assert time.monotonic() - t0 < 15
    inst = _Install(rm, "cpu", Job())            # a new job: the first one stays cancelled
    with pytest.raises(PbiError) as ei:
        inst.run_cmd([sys.executable, "-c", "import sys; print('boom-output'); sys.exit(3)"], "测试命令")
    assert ei.value.code == "DOWNLOAD_FAILED" and "退出码 3" in ei.value.message
    assert "boom-output" in ei.value.detail
    log = rm.install_log.read_text(encoding="utf-8", errors="replace")
    assert "time.sleep(60)" in log


def test_env_drops_uv_and_key_vars(rm, monkeypatch):
    monkeypatch.setenv("UV_INDEX_URL", "https://evil.example/simple")
    monkeypatch.setenv("BOTAI_API_KEY", "k")
    rm.config.update({"network": {"proxy": "none"}})
    env = _Install(rm, "cpu", Job()).env({"EXTRA": "1"})
    assert "UV_INDEX_URL" not in env and "BOTAI_API_KEY" not in env and env["NO_PROXY"] == "*"
    assert env["UV_CACHE_DIR"].endswith("uv-cache") and env["EXTRA"] == "1"


def test_disk_check(rm, monkeypatch):
    from collections import namedtuple
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(rt_mod.shutil, "disk_usage", lambda p: Usage(10**12, 10**12, 100 * 2**20))
    with pytest.raises(PbiError) as ei:
        _Install(rm, "cpu", Job()).check_disk()
    assert ei.value.code == "DISK_FULL"


def test_install_rejects_bad_variant_and_concurrency(rm):
    with pytest.raises(PbiError) as ei:
        rm.install("rocm", Job())
    assert ei.value.code == "BAD_INPUT"
    rm._installing = True
    try:
        with pytest.raises(PbiError) as ei:
            rm.install("cpu", Job())
        assert ei.value.code == "CONFLICT"
        assert rm.status()["state"] == "installing"
    finally:
        rm._installing = False


def test_failed_install_is_reported_in_status(rm, monkeypatch):
    def boom(self):
        raise PbiError("磁盘空间不足", code="DISK_FULL")

    monkeypatch.setattr(_Install, "check_disk", boom)
    with pytest.raises(PbiError):
        rm.install("cpu", Job())
    st = rm.status()
    assert st["state"] == "error" and st["error"] == "磁盘空间不足" and not rm.installing
    assert os.path.isfile(rm.install_log)
