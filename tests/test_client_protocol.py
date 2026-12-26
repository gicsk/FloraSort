"""WorkerClient against tests/fake_worker.py (SPEC 8.1 / 8.2 / 12): hello, load, embed with progress,
rank_tol, error codes, timeout kill, crash -> restart once, stdin EOF, idle stop, serialization."""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_worker  # noqa: E402

from florasort.bioclip.client import (WorkerClient, WorkerError, decode_array, encode_array,  # noqa: E402
                                         read_log_tail, worker_env)

FAKE = HERE / "fake_worker.py"
REAL = HERE.parent / "src" / "pbi_worker" / "run_worker.py"


def client(tmp_path: Path, env: dict | None = None, script: Path = FAKE, **kw) -> WorkerClient:
    return WorkerClient(Path(sys.executable), script, tmp_path / "logs" / "worker.log", tmp_path / "cwd",
                        env=env, **kw)


def jpeg(path: Path, color, size=(64, 48)) -> str:
    Image.new("RGB", size, color).save(path, "JPEG")
    return str(path)


@pytest.fixture
def model_dir(tmp_path):
    return fake_worker.make_fake_model_dir(tmp_path / "model")


@pytest.fixture
def wc(tmp_path):
    c = client(tmp_path)
    yield c
    c.stop()


def load_args(model_dir: Path) -> dict:
    return {"model_dir": str(model_dir), "device": "auto", "precision": "fp16", "preprocess": "tol_resize"}


# ------------------------------------------------------------------------------- arrays / env
def test_array_roundtrip():
    a = np.random.default_rng(0).standard_normal((3, 5)).astype(np.float32)
    d = encode_array(a)
    assert d["dtype"] == "float32" and d["shape"] == [3, 5]
    b = decode_array(d)
    assert b.dtype == np.float32 and np.array_equal(a, b) and b.flags.writeable
    h = decode_array(encode_array(a, "float16"))
    assert h.dtype == np.float32 and np.allclose(a, h, atol=2e-3)
    assert decode_array(encode_array(np.zeros((0, 7)))).shape == (0, 7)


@pytest.mark.parametrize("bad", [
    {"dtype": "float64", "shape": [1], "b64": "AAAAAAAAAAA="},
    {"dtype": "float32", "shape": [2], "b64": "AAAAAA=="},
    {"dtype": "float32", "shape": [1]},
    {"dtype": "float32", "shape": [1], "b64": "!!"},
    "not a dict",
])
def test_array_decode_rejects(bad):
    with pytest.raises(WorkerError):
        decode_array(bad)


def test_worker_env(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", r"C:\somewhere")
    monkeypatch.setenv("PLANTNET_API_KEY", "secret-key")
    env = worker_env({"EXTRA": 5})
    assert "PYTHONPATH" not in env and "PLANTNET_API_KEY" not in env
    assert env["PYTHONUTF8"] == "1" and env["HF_HUB_OFFLINE"] == "1" and env["PBI_WORKER"] == "1"
    assert env["CUDA_MODULE_LOADING"] == "LAZY" and env["EXTRA"] == "5"


# ------------------------------------------------------------------------------- protocol
def test_hello_load_embed_rank_text(tmp_path, wc, model_dir):
    hello = wc.start(timeout=60)
    assert hello["protocol"] == 1 and hello["fake"] is True
    assert wc.alive() and wc.pid
    assert wc.start() == hello                         # already running: same hello, no restart

    info = wc.call("load", load_args(model_dir))
    assert info["dim"] == fake_worker.DEFAULT_DIM and info["n_tol"] == len(fake_worker.DEFAULT_NAMES)
    assert wc.load_result == info

    photos = tmp_path / "photos"
    photos.mkdir()
    paths = [jpeg(photos / "IMG_1@Ficus_hirta.jpg", (40, 120, 40)), jpeg(photos / "b.jpg", (200, 30, 30)),
             str(photos / "missing.jpg")]
    (photos / "broken.jpg").write_bytes(b"not an image")
    paths.append(str(photos / "broken.jpg"))
    events = []
    res = wc.call("embed_images", {"paths": paths, "batch_size": 2}, on_progress=lambda d, t: events.append((d, t)))
    emb = decode_array(res["emb"])
    assert emb.shape == (4, fake_worker.DEFAULT_DIM)
    assert sorted(res["failed"]) == [2, 3] and set(res["errors"]) == {"2", "3"}
    assert np.allclose(np.linalg.norm(emb[:2], axis=1), 1, atol=1e-5) and not emb[2:].any()
    assert events == [(2, 4), (4, 4)]

    r = wc.call("rank_tol", {"q": encode_array(emb[:2]), "k": 3})
    assert len(r["idx"]) == 2 and len(r["idx"][0]) == 3 and len(r["log_z"]) == 2
    names = [n for n, _ in fake_worker.DEFAULT_NAMES]
    assert names[r["idx"][0][0]] == "Ficus hirta"
    assert r["prob"][0][0] >= r["prob"][0][1] >= r["prob"][0][2]

    t = decode_array(wc.call("text_embed", {"names": ["Ficus pumila", "Nonexistus plantus"]})["emb"])
    rows = decode_array(wc.call("tol_rows", {"idx": [names.index("Ficus pumila")]})["rows"])
    assert t.shape == (2, fake_worker.DEFAULT_DIM) and float(t[0] @ rows[0]) > 0.9


def test_error_codes(wc, model_dir):
    with pytest.raises(WorkerError) as ei:
        wc.call("embed_images", {"paths": []})
    assert ei.value.code == "NOT_LOADED" and ei.value.status == 409
    for code, status in (("CUDA_OOM", 507), ("FILE", 400), ("BAD_REQUEST", 400), ("INTERNAL", 500)):
        with pytest.raises(WorkerError) as ei:
            wc.call("fail", {"code": code, "message": "模拟错误"})
        assert (ei.value.code, ei.value.status, ei.value.message) == (code, status, "模拟错误")
    with pytest.raises(WorkerError) as ei:
        wc.call("fail", {"code": "SOMETHING_ELSE"})
    assert ei.value.code == "INTERNAL"
    with pytest.raises(WorkerError) as ei:
        wc.call("load", {"model_dir": str(model_dir), "device": "tpu"})
    assert ei.value.code == "BAD_REQUEST"
    with pytest.raises(WorkerError) as ei:
        wc.call("no_such_op")
    assert ei.value.code == "BAD_REQUEST"
    assert wc.call("echo", {"x": [1, "中文"]}) == {"x": [1, "中文"]}    # still usable after errors
    assert wc.restarts == 0


def test_timeout_kills_and_next_call_restarts(wc):
    wc.start()
    pid = wc.pid
    t0 = time.monotonic()
    with pytest.raises(WorkerError) as ei:
        wc.call("sleep", {"s": 30}, timeout=1.0)
    assert ei.value.code == "WORKER_TIMEOUT" and ei.value.status == 504
    assert time.monotonic() - t0 < 10
    assert not wc.alive()
    assert wc.call("ping") == {}
    assert wc.pid != pid


def test_progress_restarts_the_timeout(tmp_path, model_dir):
    c = client(tmp_path, env={"FAKE_WORKER_EMBED_DELAY": "0.35"})
    try:
        c.call("load", load_args(model_dir))
        paths = [jpeg(tmp_path / f"p{i}.jpg", (i * 30, 90, 90)) for i in range(6)]
        res = c.call("embed_images", {"paths": paths, "batch_size": 1}, timeout=1.0)   # 2.1 s in total
        assert res["failed"] == []
    finally:
        c.stop()


def test_crash_restarts_once_and_replays_load(tmp_path, model_dir):
    marker = tmp_path / "crashed.txt"
    c = client(tmp_path, env={"FAKE_WORKER_CRASH_OP": "embed_images", "FAKE_WORKER_CRASH_MARKER": str(marker)})
    try:
        c.call("load", load_args(model_dir))
        pid = c.pid
        res = c.call("embed_images", {"paths": [jpeg(tmp_path / "a.jpg", (10, 200, 10))]})
        assert marker.exists() and res["failed"] == []
        assert c.restarts == 1 and c.pid != pid
        assert c.load_result and c.load_result["dim"] == fake_worker.DEFAULT_DIM     # model reloaded
    finally:
        c.stop()


def test_crash_twice_raises_crashed(tmp_path, model_dir):
    c = client(tmp_path, env={"FAKE_WORKER_CRASH_OP": "embed_images"})
    try:
        c.call("load", load_args(model_dir))
        with pytest.raises(WorkerError) as ei:
            c.call("embed_images", {"paths": []})
        assert ei.value.code == "WORKER_CRASHED" and ei.value.status == 503
        assert "simulated crash" in ei.value.detail          # tail of worker.log
        assert c.restarts == 1
        with pytest.raises(WorkerError) as ei:
            c.call("crash", {"code": 7})
        assert ei.value.code == "WORKER_CRASHED"
    finally:
        c.stop()


def test_stdin_eof_ends_worker(wc):
    wc.start()
    proc = wc._proc
    proc.stdin.close()                      # what happens when the app dies
    assert proc.wait(15) == 0


def test_stop_is_graceful_and_idempotent(wc):
    wc.start()
    proc = wc._proc
    wc.stop()
    assert proc.poll() == 0 and not wc.alive()
    wc.stop()
    assert "fake worker starting" in read_log_tail(wc.log_path)


def test_start_failures(tmp_path):
    c = WorkerClient(tmp_path / "nope" / "python.exe", FAKE, tmp_path / "w.log", tmp_path)
    with pytest.raises(WorkerError) as ei:
        c.start()
    assert ei.value.code == "WORKER_NOT_INSTALLED"
    c = client(tmp_path, script=tmp_path / "missing.py")
    with pytest.raises(WorkerError) as ei:
        c.start()
    assert ei.value.code == "WORKER_START"
    c = client(tmp_path, env={"FAKE_WORKER_HELLO_DELAY": "20"})
    t0 = time.monotonic()
    with pytest.raises(WorkerError) as ei:
        c.start(timeout=1)
    assert ei.value.code == "WORKER_START" and time.monotonic() - t0 < 10 and not c.alive()


def test_real_worker_without_torch_is_not_installed(tmp_path):
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is importable here")
    c = client(tmp_path, script=REAL)
    with pytest.raises(WorkerError) as ei:
        c.start()
    assert ei.value.code == "WORKER_NOT_INSTALLED" and "缺少" in ei.value.message
    assert not c.alive()


def test_idle_stop_and_lazy_reload(tmp_path, model_dir):
    c = client(tmp_path, idle_s=0.4)
    idled = threading.Event()
    c.on_idle = idled.set
    try:
        c.call("load", load_args(model_dir))
        assert idled.wait(10) and not c.alive()
        # the next call restarts the worker and replays "load" before running
        q = np.zeros((1, fake_worker.DEFAULT_DIM), np.float32)
        q[0, 0] = 1
        r = c.call("rank_tol", {"q": encode_array(q), "k": 1})
        assert len(r["idx"]) == 1 and c.alive()
    finally:
        c.stop()


def test_idle_time_changed_while_the_worker_runs(tmp_path, model_dir):
    c = client(tmp_path, idle_s=None)                    # "never" when it started
    idled = threading.Event()
    c.on_idle = idled.set
    try:
        c.call("load", load_args(model_dir))
        assert not idled.wait(0.6) and c.alive()
        c.set_idle(0.3)
        assert idled.wait(10) and not c.alive()
        c.call("load", load_args(model_dir))
        c.set_idle(None)
        idled.clear()
        assert not idled.wait(1.0) and c.alive()
    finally:
        c.stop()


def test_explicit_stop_forgets_the_model(wc, model_dir):
    wc.call("load", load_args(model_dir))
    wc.stop()
    with pytest.raises(WorkerError) as ei:
        wc.call("tol_rows", {"idx": [0]})
    assert ei.value.code == "NOT_LOADED"


def test_calls_are_serialized(wc):
    wc.start()
    out, errors = [], []

    def run(i):
        try:
            out.append(wc.call("echo", {"i": i, "pad": "x" * 1000})["i"])
            wc.call("sleep", {"s": 0.3})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t0 = time.monotonic()
    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and sorted(out) == [0, 1, 2, 3]
    assert time.monotonic() - t0 >= 1.2            # 4 sleeps of 0.3 s, one after another


def test_no_window_flag_and_command_line(tmp_path, monkeypatch, wc):
    import subprocess

    seen = {}
    real = subprocess.Popen

    def spy(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return real(cmd, **kw)

    monkeypatch.setattr(subprocess, "Popen", spy)
    wc.start()
    assert seen["creationflags"] & getattr(subprocess, "CREATE_NO_WINDOW", 0) == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = seen["cmd"]
    assert cmd[0] == sys.executable and "-I" in cmd and cmd[cmd.index("-X") + 1] == "utf8"
    assert cmd[-2:] == ["--log", str(wc.log_path)]
    assert Path(seen["cwd"]) == tmp_path / "cwd"
    assert seen["env"]["PBI_APP_PID"] == str(os.getpid())
