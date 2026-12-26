"""JSON-lines protocol between the FloraSort app and a BioCLIP worker process.

Only stdlib + numpy: shared by the real worker (engine.py, torch) and the numpy-only
test fake (tests/fake_worker.py).

Wire format (one UTF-8 JSON object per line, ``ensure_ascii=True``, ``\\n`` terminated):
    request   {"id": 7, "op": "embed_images", "args": {...}}
    progress  {"id": 7, "event": "progress", "done": 16, "total": 64}
    success   {"id": 7, "ok": true, "result": {...}}
    failure   {"id": 7, "ok": false, "error": {"code": "CUDA_OOM|FILE|NOT_LOADED|BAD_REQUEST|INTERNAL",
                                                 "message": "..."}}
Arrays travel as {"dtype": "float32|float16", "shape": [n, d], "b64": "<little-endian bytes>"}.

A handler is any object with ``op_<name>(args: dict, progress: Callable[[int, int], None]) -> dict``
methods and an optional ``close()``. ``shutdown`` is answered by the server itself, which then
returns; EOF on stdin also ends the loop, so the worker never outlives the app.
"""
from __future__ import annotations

import base64
import json
import logging
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy as np

PROTOCOL = 1
ERROR_CODES = ("CUDA_OOM", "FILE", "NOT_LOADED", "BAD_REQUEST", "INTERNAL")
ARRAY_DTYPES = ("float32", "float16")
MAX_PATHS = 64   # embed_images
MAX_NAMES = 32   # text_embed

log = logging.getLogger("pbi_worker")

Progress = Callable[[int, int], None]


class WorkerFailure(Exception):
    """An error reported to the client as {"ok": false, "error": {...}}."""

    def __init__(self, code: str, message: str):
        if code not in ERROR_CODES:
            code = "INTERNAL"
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message}


def worker_version() -> str:
    try:
        return (Path(__file__).with_name("VERSION").read_text(encoding="utf-8").strip()) or "0.0.0"
    except OSError:
        return "0.0.0"


# --------------------------------------------------------------------------- arrays
def encode_array(a: np.ndarray, dtype: str = "float32") -> dict:
    if dtype not in ARRAY_DTYPES:
        raise ValueError(f"unsupported dtype {dtype}")
    arr = np.ascontiguousarray(np.asarray(a), dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": dtype, "shape": list(arr.shape), "b64": base64.b64encode(arr.tobytes()).decode("ascii")}


def decode_array(d: Any) -> np.ndarray:
    """Decode an array dict; raises WorkerFailure(BAD_REQUEST) on malformed input. Returns float32."""
    try:
        dtype = d["dtype"]
        shape = [int(x) for x in d["shape"]]
        raw = base64.b64decode(d["b64"], validate=True)
    except (KeyError, TypeError, ValueError) as e:
        raise WorkerFailure("BAD_REQUEST", f"数组格式错误：{e}") from None
    if dtype not in ARRAY_DTYPES or any(x < 0 for x in shape):
        raise WorkerFailure("BAD_REQUEST", f"数组格式错误：dtype={dtype} shape={shape}")
    dt = np.dtype(dtype).newbyteorder("<")
    if len(raw) != int(np.prod(shape, dtype=np.int64)) * dt.itemsize:
        raise WorkerFailure("BAD_REQUEST", "数组字节数与 shape 不符")
    return np.frombuffer(raw, dtype=dt).reshape(shape).astype(np.float32)


# --------------------------------------------------------------------------- arg helpers
def arg(args: dict, key: str, kind: type | tuple[type, ...], default: Any = ..., *, name: str | None = None) -> Any:
    """Fetch and type-check one argument; missing/invalid -> BAD_REQUEST."""
    if key not in args or args[key] is None:
        if default is ...:
            raise WorkerFailure("BAD_REQUEST", f"缺少参数 {name or key}")
        return default
    v = args[key]
    if kind is float and isinstance(v, int) and not isinstance(v, bool):
        v = float(v)
    if isinstance(v, bool) and kind is not bool and (kind is int or kind is float):
        raise WorkerFailure("BAD_REQUEST", f"参数 {name or key} 类型错误")
    if not isinstance(v, kind):
        raise WorkerFailure("BAD_REQUEST", f"参数 {name or key} 类型错误")
    return v


def str_list(args: dict, key: str, max_len: int) -> list[str]:
    v = arg(args, key, list)
    if len(v) > max_len:
        raise WorkerFailure("BAD_REQUEST", f"{key} 最多 {max_len} 个，收到 {len(v)} 个")
    if not all(isinstance(x, str) for x in v):
        raise WorkerFailure("BAD_REQUEST", f"{key} 必须是字符串列表")
    return v


def int_list(args: dict, key: str) -> list[int]:
    v = arg(args, key, list)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        raise WorkerFailure("BAD_REQUEST", f"{key} 必须是整数列表")
    return v


# --------------------------------------------------------------------------- server
class Server:
    def __init__(self, handler: Any, inp: BinaryIO, out: BinaryIO):
        self.handler = handler
        self.inp = inp
        self.out = out
        self._lock = threading.Lock()

    def send(self, obj: dict) -> None:
        line = json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"
        with self._lock:
            self.out.write(line)
            self.out.flush()

    def _fail(self, rid: Any, code: str, message: str) -> None:
        self.send({"id": rid, "ok": False, "error": {"code": code, "message": message}})

    def serve(self) -> int:
        """Run until shutdown or EOF. Returns the process exit code (0)."""
        try:
            while True:
                line = self.inp.readline()
                if not line:
                    log.info("stdin closed, exiting")
                    return 0
                line = line.strip()
                if not line:
                    continue
                if self.handle_line(line):
                    return 0
        finally:
            close = getattr(self.handler, "close", None)
            if close:
                try:
                    close()
                except Exception:  # noqa: BLE001 - best effort cleanup on exit
                    log.exception("handler close failed")

    def handle_line(self, line: bytes) -> bool:
        """Process one request line. Returns True when the worker should exit."""
        try:
            req = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            self._fail(None, "BAD_REQUEST", f"请求不是有效的 JSON：{e}")
            return False
        if not isinstance(req, dict):
            self._fail(None, "BAD_REQUEST", "请求必须是 JSON 对象")
            return False
        rid = req.get("id")
        op = req.get("op")
        args = req.get("args") or {}
        if not isinstance(op, str) or not isinstance(args, dict):
            self._fail(rid, "BAD_REQUEST", "请求缺少 op，或 args 不是对象")
            return False
        if op == "shutdown":
            self.send({"id": rid, "ok": True, "result": {}})
            log.info("shutdown requested")
            return True
        fn = getattr(self.handler, "op_" + op, None) if op.isidentifier() else None
        if fn is None:
            self._fail(rid, "BAD_REQUEST", f"未知操作：{op}")
            return False

        def progress(done: int, total: int) -> None:
            self.send({"id": rid, "event": "progress", "done": int(done), "total": int(total)})

        try:
            result = fn(args, progress)
            self.send({"id": rid, "ok": True, "result": result if result is not None else {}})
        except WorkerFailure as e:
            log.warning("op %s failed: %s %s", op, e.code, e.message)
            self._fail(rid, e.code, e.message)
        except MemoryError:
            log.exception("op %s: out of memory", op)
            self._fail(rid, "INTERNAL", "内存不足")
        except Exception as e:  # noqa: BLE001 - every failure must be reported, not crash the worker
            log.error("op %s crashed:\n%s", op, traceback.format_exc())
            self._fail(rid, "INTERNAL", f"{type(e).__name__}: {e}")
        return False


def setup_logging(log_path: str | None, level: int = logging.INFO) -> None:
    """Log to the given file (append, utf-8) or to stderr."""
    if log_path:
        try:
            handler: logging.Handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        except OSError:
            handler = logging.StreamHandler(sys.stderr)
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s worker[%(process)d] %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    # third-party libraries (open_clip logs config parsing at INFO on the root logger) stay at WARNING
    root.setLevel(logging.DEBUG if level <= logging.DEBUG else logging.WARNING)
    logging.getLogger("pbi_worker").setLevel(level)


def protect_stdout() -> BinaryIO:
    """Return a private binary stream for protocol output and point fd 1 / sys.stdout at stderr,
    so that prints from third-party code (Python or native) cannot corrupt the protocol."""
    try:
        import os

        sys.stdout.flush()
        proto_fd = os.dup(1)
        os.dup2(2, 1)
        out = os.fdopen(proto_fd, "wb")
    except (OSError, AttributeError, ValueError):
        out = sys.stdout.buffer
    sys.stdout = sys.stderr
    return out
