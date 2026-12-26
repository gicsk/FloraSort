"""Tests for src/pbi_worker/protocol.py, run_worker.py bootstrap and tests/fake_worker.py (no torch needed)."""
from __future__ import annotations

import io
import json
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKER_DIR = ROOT / "src" / "pbi_worker"
FAKE = HERE / "fake_worker.py"
sys.path.insert(0, str(HERE))
import fake_worker  # noqa: E402

protocol = fake_worker.protocol


# --------------------------------------------------------------------------- helpers
class WorkerProc:
    """Minimal synchronous client for the JSON-lines protocol (independent of bioclip/client.py)."""

    def __init__(self, script: Path, log: Path, env: dict | None = None, python: str = sys.executable):
        import os

        full_env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        full_env.pop("PYTHONPATH", None)
        full_env.update(env or {})
        self.p = subprocess.Popen([python, "-s", "-u", "-X", "utf8", str(script), "--log", str(log)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "ab"),
                                  env=full_env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.q: queue.Queue = queue.Queue()
        self.rid = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line)
        self.q.put(None)

    def send_raw(self, data: bytes) -> None:
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def recv(self, timeout: float = 30):
        line = self.q.get(timeout=timeout)
        return None if line is None else json.loads(line)

    def call(self, op: str, args: dict | None = None, timeout: float = 60):
        self.rid += 1
        self.send_raw((json.dumps({"id": self.rid, "op": op, "args": args or {}}) + "\n").encode())
        events = []
        deadline = time.monotonic() + timeout
        while True:
            msg = self.recv(max(0.1, deadline - time.monotonic()))
            if msg is None:
                raise EOFError("worker exited")
            assert msg["id"] == self.rid
            if msg.get("event") == "progress":
                events.append((msg["done"], msg["total"]))
                continue
            return msg, events

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait(10)


def make_jpeg(path: Path, color, size=(64, 48)) -> Path:
    from PIL import Image

    Image.new("RGB", size, color).save(path, "JPEG", quality=90)
    return path


# --------------------------------------------------------------------------- arrays / args
def test_array_roundtrip():
    a = np.random.default_rng(0).standard_normal((3, 5)).astype(np.float32)
    d = protocol.encode_array(a)
    assert d["dtype"] == "float32" and d["shape"] == [3, 5]
    assert np.array_equal(protocol.decode_array(json.loads(json.dumps(d))), a)
    h = protocol.decode_array(protocol.encode_array(a, "float16"))
    assert h.dtype == np.float32 and np.allclose(h, a, atol=2e-3)
    assert protocol.decode_array(protocol.encode_array(np.zeros((0, 4)))).shape == (0, 4)


@pytest.mark.parametrize("bad", [
    {"dtype": "float64", "shape": [1], "b64": "AAAAAAAAAAA="},
    {"dtype": "float32", "shape": [2], "b64": "AAAAAA=="},
    {"dtype": "float32", "shape": [1], "b64": "!!"},
    {"shape": [1]},
    "nope",
])
def test_array_decode_rejects(bad):
    with pytest.raises(protocol.WorkerFailure) as ei:
        protocol.decode_array(bad)
    assert ei.value.code == "BAD_REQUEST"


def test_arg_helpers():
    assert protocol.arg({"k": 3}, "k", int) == 3
    assert protocol.arg({}, "k", int, 5) == 5
    assert protocol.arg({"x": 1}, "x", float) == 1.0
    for bad in ({"k": "3"}, {"k": True}, {}):
        with pytest.raises(protocol.WorkerFailure):
            protocol.arg(bad, "k", int)
    with pytest.raises(protocol.WorkerFailure):
        protocol.str_list({"paths": ["a"] * 65}, "paths", 64)
    with pytest.raises(protocol.WorkerFailure):
        protocol.int_list({"idx": [1, "2"]}, "idx")


def test_unknown_error_code_maps_to_internal():
    assert protocol.WorkerFailure("WHATEVER", "x").code == "INTERNAL"


# --------------------------------------------------------------------------- in-process server
class _Handler:
    closed = False

    def op_add(self, args, progress):
        progress(1, 2)
        progress(2, 2)
        return {"sum": args["a"] + args["b"]}

    def op_none(self, args, progress):
        return None

    def op_fail(self, args, progress):
        raise protocol.WorkerFailure("FILE", "找不到")

    def op_boom(self, args, progress):
        raise ValueError("bad thing")

    def close(self):
        _Handler.closed = True


def _run_server(lines: list[bytes]) -> tuple[list[dict], int]:
    inp = io.BytesIO(b"".join(lines))
    out = io.BytesIO()
    code = protocol.Server(_Handler(), inp, out).serve()
    raw = out.getvalue()
    assert raw.isascii()  # ensure_ascii=True on the wire
    return [json.loads(x) for x in raw.splitlines()], code


def test_server_dispatch_progress_errors_and_shutdown():
    _Handler.closed = False
    msgs, code = _run_server([
        b'{"id":1,"op":"add","args":{"a":2,"b":3}}\n',
        b"\n",
        b"not json\n",
        b'{"id":2,"op":"nope"}\n',
        b'{"id":3,"op":"fail"}\n',
        b'{"id":4,"op":"boom"}\n',
        b'{"id":5,"op":"none"}\n',
        b'{"id":6,"op":"__class__"}\n',
        b'{"id":7,"op":"add","args":[1]}\n',
        b'{"id":8,"op":"shutdown"}\n',
        b'{"id":9,"op":"add","args":{"a":1,"b":1}}\n',   # after shutdown: never answered
    ])
    assert code == 0 and _Handler.closed
    assert msgs[0] == {"id": 1, "event": "progress", "done": 1, "total": 2}
    assert msgs[1] == {"id": 1, "event": "progress", "done": 2, "total": 2}
    assert msgs[2] == {"id": 1, "ok": True, "result": {"sum": 5}}
    assert msgs[3]["id"] is None and msgs[3]["error"]["code"] == "BAD_REQUEST"
    assert msgs[4]["error"]["code"] == "BAD_REQUEST" and "nope" in msgs[4]["error"]["message"]
    assert msgs[5]["error"] == {"code": "FILE", "message": "找不到"}
    assert msgs[6]["error"]["code"] == "INTERNAL" and "bad thing" in msgs[6]["error"]["message"]
    assert msgs[7] == {"id": 5, "ok": True, "result": {}}
    assert msgs[8]["error"]["code"] == "BAD_REQUEST"
    assert msgs[9]["error"]["code"] == "BAD_REQUEST"
    assert msgs[10] == {"id": 8, "ok": True, "result": {}}
    assert len(msgs) == 11


def test_server_exits_on_eof():
    msgs, code = _run_server([b'{"id":1,"op":"none"}\n'])
    assert code == 0 and msgs == [{"id": 1, "ok": True, "result": {}}]


def test_templates():
    _ = fake_worker  # pbi_worker package registered
    from pbi_worker import templates

    assert len(templates.OPENAI_IMAGENET_TEMPLATES) == 80
    assert len(set(templates.OPENAI_IMAGENET_TEMPLATES)) == 80
    r = templates.render("Ficus hirta")
    assert r[0] == "a bad photo of a Ficus hirta." and r[-1] == "a tattoo of the Ficus hirta."
    assert all(t.count("{}") == 1 for t in templates.OPENAI_IMAGENET_TEMPLATES)


def test_worker_package_never_imports_app():
    pat = re.compile(r"^\s*(from|import)\s+florasort\b", re.M)
    for f in WORKER_DIR.glob("*.py"):
        assert not pat.search(f.read_text(encoding="utf-8")), f
    assert (WORKER_DIR / "VERSION").read_text(encoding="utf-8").strip() == protocol.worker_version()


# --------------------------------------------------------------------------- fake worker subprocess
@pytest.fixture
def fake_model(tmp_path):
    return fake_worker.make_fake_model_dir(tmp_path / "models" / "fake-1", dim=32)


def test_fake_worker_full_protocol(tmp_path, fake_model):
    photos = tmp_path / "photos"
    photos.mkdir()
    red1 = make_jpeg(photos / "red1.jpg", (220, 30, 30))
    red2 = make_jpeg(photos / "red2.jpg", (210, 40, 35), size=(80, 60))
    green = make_jpeg(photos / "green.jpg", (30, 200, 40))
    tagged = make_jpeg(photos / "IMG_1@Ficus_hirta.jpg", (100, 100, 100))
    junk = photos / "junk.jpg"
    junk.write_bytes(b"not an image")
    paths = [str(red1), str(red2), str(green), str(photos / "missing.jpg"), str(junk), str(tagged)]

    w = WorkerProc(FAKE, tmp_path / "worker.log")
    try:
        r, _ = w.call("hello")
        assert r["ok"] and r["result"]["protocol"] == 1 and r["result"]["fake"] is True
        r, _ = w.call("embed_images", {"paths": paths})
        assert r["error"]["code"] == "NOT_LOADED"
        r, _ = w.call("load", {"model_dir": str(tmp_path / "nope")})
        assert r["error"]["code"] == "FILE"
        r, ev = w.call("load", {"model_dir": str(fake_model), "device": "auto", "precision": "fp16"})
        assert r["ok"], r
        info = r["result"]
        assert info["dim"] == 32 and info["n_tol"] == len(fake_worker.DEFAULT_NAMES) and info["model_id"] == "fake-bioclip"
        assert ev[-1] == (3, 3)

        r, ev = w.call("embed_images", {"paths": paths, "batch_size": 2})
        assert r["ok"], r
        res = r["result"]
        emb = protocol.decode_array(res["emb"])
        assert emb.shape == (6, 32)
        assert res["failed"] == [3, 4] and set(res["errors"]) == {"3", "4"}
        assert np.allclose(emb[[3, 4]], 0)
        assert np.allclose(np.linalg.norm(emb[[0, 1, 2, 5]], axis=1), 1, atol=1e-5)
        assert emb[0] @ emb[1] > 0.9 > emb[0] @ emb[2]  # colour-aware
        assert ev and ev[-1] == (6, 6) and all(d <= t for d, t in ev)
        # deterministic across calls
        r2, _ = w.call("embed_images", {"paths": [str(red1)]})
        assert np.allclose(protocol.decode_array(r2["result"]["emb"])[0], emb[0])

        r, _ = w.call("rank_tol", {"q": protocol.encode_array(emb[[5, 0]]), "k": 3})
        assert r["ok"], r
        names = fake_worker.DEFAULT_NAMES
        assert names[r["result"]["idx"][0][0]][0] == "Ficus hirta"
        assert r["result"]["prob"][0][0] > 0.9
        assert len(r["result"]["idx"]) == 2 and len(r["result"]["log_z"]) == 2
        assert all(len(row) == 3 for row in r["result"]["prob"])
        r, _ = w.call("rank_tol", {"q": protocol.encode_array(np.zeros((1, 7))), "k": 3})
        assert r["error"]["code"] == "BAD_REQUEST"

        r, _ = w.call("tol_rows", {"idx": [0, 2]})
        rows = protocol.decode_array(r["result"]["rows"])
        assert rows.shape == (2, 32)
        r, _ = w.call("tol_rows", {"idx": [10_000]})
        assert r["error"]["code"] == "BAD_REQUEST"

        r, ev = w.call("text_embed", {"names": ["Ficus hirta", "Nonexistus plantus"]})
        txt = protocol.decode_array(r["result"]["emb"])
        assert txt.shape == (2, 32) and ev[-1] == (2, 2)
        assert txt[0] @ rows[0] > 0.9  # Ficus hirta is row 0 of DEFAULT_NAMES
        r, _ = w.call("text_embed", {"names": ["x"] * 33})
        assert r["error"]["code"] == "BAD_REQUEST"

        r, _ = w.call("label_embeddings", {"names": ["Ficus hirta", "Nonexistus plantus"], "idx": [0, -1]})
        lab = protocol.decode_array(r["result"]["emb"])
        assert r["result"]["source"] == ["tol", "text"]
        assert np.allclose(lab[0], rows[0]) and np.allclose(lab[1], txt[1])

        r, _ = w.call("fail", {"code": "CUDA_OOM", "message": "模拟"})
        assert r["error"] == {"code": "CUDA_OOM", "message": "模拟"}
        r, _ = w.call("unload")
        assert r["ok"]
        r, _ = w.call("rank_tol", {"q": protocol.encode_array(emb[:1])})
        assert r["error"]["code"] == "NOT_LOADED"
        r, _ = w.call("ping")
        assert r == {"id": w.rid, "ok": True, "result": {}}
        r, _ = w.call("shutdown")
        assert r["ok"]
        assert w.p.wait(10) == 0
    finally:
        w.close()
    assert "fake worker starting" in (tmp_path / "worker.log").read_text(encoding="utf-8")


def test_fake_worker_exits_on_stdin_eof(tmp_path):
    w = WorkerProc(FAKE, tmp_path / "worker.log")
    try:
        assert w.call("ping")[0]["ok"]
        w.p.stdin.close()
        assert w.p.wait(10) == 0
    finally:
        w.close()


def test_fake_worker_crash_once(tmp_path, fake_model):
    marker = tmp_path / "crashed.flag"
    env = {"FAKE_WORKER_CRASH_OP": "load", "FAKE_WORKER_CRASH_MARKER": str(marker)}
    w = WorkerProc(FAKE, tmp_path / "worker.log", env=env)
    try:
        with pytest.raises(EOFError):
            w.call("load", {"model_dir": str(fake_model)})
        assert w.p.wait(10) == 3 and marker.exists()
    finally:
        w.close()
    w = WorkerProc(FAKE, tmp_path / "worker.log", env=env)   # "restarted" worker
    try:
        assert w.call("load", {"model_dir": str(fake_model)})[0]["ok"]
    finally:
        w.close()


def test_fake_worker_oom_and_delay(tmp_path, fake_model):
    img = make_jpeg(tmp_path / "a.jpg", (1, 2, 3))
    w = WorkerProc(FAKE, tmp_path / "worker.log", env={"FAKE_WORKER_OOM": "1"})
    try:
        w.call("load", {"model_dir": str(fake_model)})
        assert w.call("embed_images", {"paths": [str(img)]})[0]["error"]["code"] == "CUDA_OOM"
    finally:
        w.close()
    w = WorkerProc(FAKE, tmp_path / "worker.log", env={"FAKE_WORKER_EMBED_DELAY": "0.05"})
    try:
        w.call("load", {"model_dir": str(fake_model)})
        msg, ev = w.call("embed_images", {"paths": [str(img)] * 4, "batch_size": 1})
        assert msg["ok"] and ev == [(1, 4), (2, 4), (3, 4), (4, 4)]
    finally:
        w.close()


def test_make_fake_model_dir_layout(tmp_path):
    d = fake_worker.make_fake_model_dir(tmp_path / "m", names=["A b", "C d"], dim=8, model_id="x")
    arr = np.load(d / "tol_plants_f16.npy")
    assert arr.dtype == np.float16 and arr.shape == (8, 2) and arr.flags.c_contiguous
    meta = json.loads((d / "tol_plants.json").read_text(encoding="utf-8"))
    assert meta["names"] == ["A b", "C d"] and meta["n_all"] == 2
    assert json.loads((d / "model.json").read_text(encoding="utf-8"))["id"] == "x"


# --------------------------------------------------------------------------- real worker script without torch
def test_run_worker_without_torch_reports_missing_deps(tmp_path):
    """run_worker.py under .venv-build (no torch): bootstrap works, ops fail cleanly, exit on shutdown."""
    pytest.importorskip("numpy")
    import importlib.util

    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is importable here; this test needs a torch-free interpreter")
    w = WorkerProc(WORKER_DIR / "run_worker.py", tmp_path / "worker.log")
    try:
        r, _ = w.call("ping")
        assert r["ok"]
        r, _ = w.call("hello")
        assert r["error"]["code"] == "INTERNAL" and "torch" in r["error"]["message"]
        r, _ = w.call("shutdown")
        assert r["ok"] and w.p.wait(10) == 0
    finally:
        w.close()
    log = (tmp_path / "worker.log").read_text(encoding="utf-8")
    assert "starting" in log and "cannot initialise engine" in log


def test_run_worker_version():
    out = subprocess.run([sys.executable, "-s", str(WORKER_DIR / "run_worker.py"), "--version"],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and out.stdout.strip() == protocol.worker_version()
