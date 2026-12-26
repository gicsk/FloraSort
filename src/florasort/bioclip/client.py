"""WorkerClient: runs the BioCLIP worker (src/pbi_worker/run_worker.py) in an external Python and
talks to it with the JSON-lines protocol of SPEC 8.1 / 8.2.

    <python.exe> -I -B -u -X utf8 <worker_script> --log <logs>\\worker.log
    cwd = <data>\\cache\\tmp; stdin/stdout = pipes; stderr appended to worker.log; CREATE_NO_WINDOW

* One request at a time (an RLock serializes callers); a reader thread parses stdout.
* `timeout` of call() is the longest the worker may stay silent: every progress event of the
  request restarts the clock. On expiry the worker is killed and WORKER_TIMEOUT is raised.
* An unexpected exit is handled by restarting the worker once (re-sending the last "load" so the
  model is back) and retrying the request; a second exit raises WORKER_CRASHED with the last 20
  lines of worker.log in `detail`.
* After `idle_s` seconds without calls the worker is stopped (frees VRAM/RAM); the next call
  starts it again and reloads the model it had. stop() (explicit) forgets the model.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import __version__
from ..errors import PbiError
from ..llm_vendors import KEY_NAMES

log = logging.getLogger(__name__)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PROTOCOL = 1
ARRAY_DTYPES = ("float32", "float16")
LOG_TAIL_LINES = 20
LOAD_TIMEOUT = 900.0         # replaying "load" after a restart (cold CUDA start + big checkpoints)

WORKER_CODES = ("WORKER_NOT_INSTALLED", "WORKER_START", "WORKER_CRASHED", "WORKER_TIMEOUT", "CUDA_OOM",
                "FILE", "NOT_LOADED", "BAD_REQUEST", "INTERNAL")
_STATUS = {"WORKER_NOT_INSTALLED": 412, "WORKER_START": 503, "WORKER_CRASHED": 503, "WORKER_TIMEOUT": 504,
           "CUDA_OOM": 507, "FILE": 400, "NOT_LOADED": 409, "BAD_REQUEST": 400, "INTERNAL": 500}
# Removed from the worker's environment: interpreter overrides and the app's API keys.
_ENV_DROP = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT", "PYTHONEXECUTABLE",
             "PLANTNET_API_KEY", "BOTAI_API_KEY", *(k.upper() for k in KEY_NAMES),
             "OPENBLAS_NUM_THREADS")       # __main__ limits it for the main process only
_ENV_ADD = {"PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "CUDA_MODULE_LOADING": "LAZY"}


class WorkerError(PbiError):
    """A worker failure. code: WORKER_NOT_INSTALLED | WORKER_START | WORKER_CRASHED | WORKER_TIMEOUT
    | CUDA_OOM | FILE | NOT_LOADED | BAD_REQUEST | INTERNAL (the last five come from the worker)."""

    code, status = "INTERNAL", 500

    def __init__(self, message: str, *, code: str = "INTERNAL", detail: str = "", status: int | None = None):
        super().__init__(message, code=code, detail=detail, status=status or _STATUS.get(code, 500))


# ----------------------------------------------------------------------------------------- arrays
def encode_array(a: np.ndarray, dtype: str = "float32") -> dict:
    """{"dtype", "shape", "b64"}: little-endian raw bytes, base64 (SPEC 8.2)."""
    if dtype not in ARRAY_DTYPES:
        raise ValueError(f"unsupported dtype {dtype}")
    arr = np.ascontiguousarray(np.asarray(a), dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": dtype, "shape": list(arr.shape), "b64": base64.b64encode(arr.tobytes()).decode("ascii")}


def decode_array(d: Any) -> np.ndarray:
    """Inverse of encode_array; always returns a writable float32 array."""
    try:
        dtype = d["dtype"]
        shape = [int(x) for x in d["shape"]]
        raw = base64.b64decode(d["b64"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkerError("worker 返回的数组格式错误", code="INTERNAL", detail=str(exc)) from None
    if dtype not in ARRAY_DTYPES or any(x < 0 for x in shape):
        raise WorkerError("worker 返回的数组格式错误", code="INTERNAL", detail=f"dtype={dtype} shape={shape}")
    dt = np.dtype(dtype).newbyteorder("<")
    if len(raw) != int(np.prod(shape, dtype=np.int64)) * dt.itemsize:
        raise WorkerError("worker 返回的数组字节数与形状不符", code="INTERNAL", detail=f"shape={shape}")
    return np.frombuffer(raw, dtype=dt).reshape(shape).astype(np.float32)


def worker_env(extra: dict | None = None) -> dict:
    """Environment for a worker / probe subprocess (SPEC 8.1)."""
    env = {k: v for k, v in os.environ.items() if k.upper() not in _ENV_DROP}
    env.update(_ENV_ADD)
    env["PBI_WORKER"] = "1"
    env["PBI_APP_VERSION"] = __version__
    env["PBI_APP_PID"] = str(os.getpid())
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


def read_log_tail(path: Path, n: int = LOG_TAIL_LINES) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 64 * 1024))
            data = fh.read()
    except OSError:
        return ""
    lines = data.decode("utf-8", "replace").splitlines()
    return "\n".join(lines[-n:])


# ----------------------------------------------------------------------------------------- client
class WorkerClient:
    def __init__(self, python_exe: Path, script: Path, log_path: Path, cwd: Path, env: dict | None = None,
                 *, idle_s: float | None = None):
        self.python_exe = Path(python_exe)
        self.script = Path(script)
        self.log_path = Path(log_path)
        self.cwd = Path(cwd)
        self.extra_env = dict(env or {})
        self.idle_s = float(idle_s) if idle_s else None
        self.on_idle: Callable[[], None] | None = None   # called after an idle stop
        self.hello: dict | None = None
        self.load_result: dict | None = None
        self.restarts = 0
        self._lock = threading.RLock()        # serializes requests
        self._gen_lock = threading.Lock()
        self._gen = 0                          # bumped by stop(); an interrupted call does not restart
        self._proc: subprocess.Popen | None = None
        self._inbox: queue.Queue | None = None
        self._rid = 0
        self._load_args: dict | None = None
        self._busy = False
        self._last_used = time.monotonic()
        self._idle_thread: threading.Thread | None = None

    # ------------------------------------------------------------------------------ public
    def alive(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def pid(self) -> int | None:
        p = self._proc
        return p.pid if p is not None and p.poll() is None else None

    def start(self, timeout: float = 60) -> dict:
        """Start the worker (if it is not running) and return its hello result."""
        with self._lock:
            if self.alive() and self.hello is not None:
                return dict(self.hello)
            return self._start_locked(timeout)

    def call(self, op: str, args: dict | None = None, *, timeout: float = 120,
             on_progress: Callable[[int, int], None] | None = None) -> dict:
        """Send one request and return its result; raises WorkerError (or whatever on_progress raises)."""
        with self._lock:
            self._busy = True
            with self._gen_lock:
                gen = self._gen
            try:
                if not self.alive():
                    self._start_locked(60, replay=op not in ("load", "hello"))
                try:
                    return self._send_op(op, args or {}, timeout, on_progress)
                except WorkerError as exc:
                    if exc.code != "WORKER_CRASHED" or op == "shutdown":
                        raise
                    with self._gen_lock:
                        stopped = self._gen != gen
                    if stopped:
                        raise WorkerError("BioCLIP worker 已被停止", code="WORKER_CRASHED") from None
                    log.warning("worker exited during %s; restarting it once", op)
                    self.restarts += 1
                    try:
                        self._start_locked(60, replay=op not in ("load", "hello"))
                    except WorkerError as exc2:
                        raise WorkerError("BioCLIP worker 崩溃后无法重新启动", code="WORKER_CRASHED",
                                          detail=f"{exc2.message}\n{self.log_tail()}") from None
                    try:
                        return self._send_op(op, args or {}, timeout, on_progress)
                    except WorkerError as exc3:
                        if exc3.code == "WORKER_CRASHED":
                            raise WorkerError("BioCLIP worker 连续两次意外退出", code="WORKER_CRASHED",
                                              detail=self.log_tail()) from None
                        raise
            finally:
                self._busy = False
                self._last_used = time.monotonic()

    def stop(self, timeout: float = 5) -> None:
        """Ask the worker to shut down, close stdin, terminate it if it does not exit in time."""
        with self._gen_lock:
            self._gen += 1
        got = self._lock.acquire(timeout=max(0.0, timeout))
        try:
            self._stop_locked(timeout, graceful=got)
        finally:
            if got:
                self._lock.release()

    close = stop

    def log_tail(self, n: int = LOG_TAIL_LINES) -> str:
        return read_log_tail(self.log_path, n)

    # ------------------------------------------------------------------------------ internals
    def _start_locked(self, timeout: float, replay: bool = False) -> dict:
        self._kill()
        self._spawn()
        try:
            hello = self._request("hello", {}, timeout, None)
        except WorkerError as exc:
            self._kill()
            tail = self.log_tail()
            if exc.code == "INTERNAL" and ("缺少依赖" in exc.message or "No module named" in exc.message):
                raise WorkerError(f"所选 Python 缺少 BioCLIP 依赖：{exc.message}", code="WORKER_NOT_INSTALLED",
                                  detail=tail) from None
            if exc.code in ("WORKER_CRASHED", "WORKER_TIMEOUT"):
                why = "启动超时" if exc.code == "WORKER_TIMEOUT" else "启动后立即退出"
                raise WorkerError(f"BioCLIP worker {why}（详情见 worker.log）", code="WORKER_START",
                                  detail=tail) from None
            raise WorkerError(f"BioCLIP worker 启动失败：{exc.message}", code="WORKER_START", detail=tail) from None
        if hello.get("protocol") != PROTOCOL:
            self._kill()
            raise WorkerError("BioCLIP worker 的协议版本与本程序不符", code="WORKER_START",
                              detail=f"protocol={hello.get('protocol')!r}")
        self.hello = hello
        log.info("worker ready: pid %s, python %s, torch %s, cuda %s", hello.get("pid"), hello.get("python"),
                 hello.get("torch"), hello.get("cuda"))
        if replay and self._load_args:
            self.load_result = self._request("load", self._load_args, LOAD_TIMEOUT, None)
        self._last_used = time.monotonic()
        self._start_idle_timer()
        return dict(hello)

    def _spawn(self) -> None:
        if not self.python_exe.is_file():
            raise WorkerError(f"找不到 BioCLIP 运行环境的 Python：{self.python_exe}", code="WORKER_NOT_INSTALLED")
        if not self.script.is_file():
            raise WorkerError(f"找不到 BioCLIP worker 脚本：{self.script}", code="WORKER_START")
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(self.python_exe), "-I", "-B", "-u", "-X", "utf8", str(self.script), "--log", str(self.log_path)]
        with open(self.log_path, "ab") as fh:
            fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} starting worker: {self.python_exe}\n"
                     .encode("utf-8"))
            fh.flush()
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=fh,
                                        cwd=str(self.cwd), env=worker_env(self.extra_env),
                                        creationflags=CREATE_NO_WINDOW)
            except OSError as exc:
                raise WorkerError(f"无法启动 BioCLIP worker：{exc}", code="WORKER_START") from None
        inbox: queue.Queue = queue.Queue()
        threading.Thread(target=self._reader, args=(proc, inbox), daemon=True, name="pbi-worker-reader").start()
        self._proc, self._inbox = proc, inbox
        self.hello = self.load_result = None
        log.info("worker started (pid %d): %s", proc.pid, " ".join(cmd[:2] + cmd[6:7]))

    @staticmethod
    def _reader(proc: subprocess.Popen, inbox: queue.Queue) -> None:
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    log.warning("worker wrote a non-protocol line: %r", line[:200])
                    continue
                if isinstance(msg, dict):
                    inbox.put(msg)
        except (OSError, ValueError):
            pass
        finally:
            inbox.put(None)

    def _send_op(self, op: str, args: dict, timeout: float, on_progress) -> dict:
        result = self._request(op, args, timeout, on_progress)
        if op == "load":
            self._load_args, self.load_result = dict(args), dict(result)
        elif op == "unload":
            self._load_args = self.load_result = None
        return result

    def _request(self, op: str, args: dict, timeout: float, on_progress) -> dict:
        proc, inbox = self._proc, self._inbox
        if proc is None or inbox is None or proc.poll() is not None:
            raise WorkerError("BioCLIP worker 没有在运行", code="WORKER_CRASHED", detail=self.log_tail())
        self._rid += 1
        rid = self._rid
        line = json.dumps({"id": rid, "op": op, "args": args}, ensure_ascii=True,
                          separators=(",", ":")).encode("ascii") + b"\n"
        try:
            proc.stdin.write(line)
            proc.stdin.flush()
        except (OSError, ValueError):
            self._reap(proc)
            raise WorkerError("BioCLIP worker 已退出", code="WORKER_CRASHED", detail=self.log_tail()) from None
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill()
                raise WorkerError(f"BioCLIP worker 超过 {timeout:.0f} 秒没有响应（{op}），已强制结束",
                                  code="WORKER_TIMEOUT", detail=self.log_tail())
            try:
                msg = inbox.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if msg is None:
                code = self._reap(proc)
                raise WorkerError(f"BioCLIP worker 意外退出（退出码 {code}）", code="WORKER_CRASHED",
                                  detail=self.log_tail())
            if msg.get("id") != rid:
                log.debug("dropping stale worker message for id %s", msg.get("id"))
                continue
            if msg.get("event") == "progress":
                deadline = time.monotonic() + timeout
                if on_progress is not None:
                    on_progress(int(msg.get("done") or 0), int(msg.get("total") or 0))
                continue
            if msg.get("ok"):
                result = msg.get("result")
                return result if isinstance(result, dict) else {}
            err = msg.get("error") or {}
            code = str(err.get("code") or "INTERNAL")
            if code not in WORKER_CODES:
                code = "INTERNAL"
            raise WorkerError(str(err.get("message") or "BioCLIP worker 出错"), code=code, detail=f"op={op}")

    def _reap(self, proc: subprocess.Popen) -> int | None:
        try:
            return proc.wait(5)
        except subprocess.TimeoutExpired:
            return None

    def _kill(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            log.warning("worker pid %s did not exit after kill", proc.pid)
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        self._proc = None
        self.hello = self.load_result = None

    def _stop_locked(self, timeout: float, graceful: bool = True, forget: bool = True) -> None:
        """forget=False (idle stop) keeps the last load arguments, so a call that arrives later
        restarts the worker and replays "load" before running."""
        proc = self._proc
        if forget:
            self._load_args = None
        if proc is None:
            self.hello = self.load_result = None
            return
        if graceful and proc.poll() is None:
            try:
                self._request("shutdown", {}, timeout, None)
            except WorkerError:
                pass
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            log.warning("worker pid %s did not exit; terminating", proc.pid)
            try:
                proc.terminate()
                proc.wait(5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
        if self._proc is proc:
            self._kill()
        log.info("worker stopped")

    def set_idle(self, idle_s: float | None) -> None:
        """Another idle time, also for a worker that is running (None: never stop it)."""
        self.idle_s = float(idle_s) if idle_s else None
        if self.alive():
            self._start_idle_timer()

    def _start_idle_timer(self) -> None:
        if not self.idle_s or (self._idle_thread is not None and self._idle_thread.is_alive()):
            return
        self._idle_thread = threading.Thread(target=self._idle_loop, daemon=True, name="pbi-worker-idle")
        self._idle_thread.start()

    def _idle_loop(self) -> None:
        while True:
            time.sleep(max(0.05, min(15.0, (self.idle_s or 60) / 4)))
            proc, idle = self._proc, self.idle_s            # set_idle can change it at any time
            if proc is None or proc.poll() is not None:
                return
            if not idle or self._busy or time.monotonic() - self._last_used < idle:
                continue
            if not self._lock.acquire(blocking=False):
                continue
            stopped = False
            try:
                if self._proc is proc and not self._busy and time.monotonic() - self._last_used >= idle:
                    log.info("worker idle for %.0f s; stopping it", idle)
                    self._stop_locked(5, forget=False)
                    stopped = True
            finally:
                self._lock.release()
            if stopped:
                cb = self.on_idle
                if cb is not None:
                    try:
                        cb()
                    except Exception:  # noqa: BLE001 - a callback must not kill the timer thread
                        log.exception("on_idle callback failed")
                return
