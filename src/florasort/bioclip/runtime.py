"""The Python that runs the BioCLIP worker (SPEC 4.8 / 5.4 / 8.5).

Sources, in order: env PBI_WORKER_PYTHON > config.bioclip.python_exe ("use an existing Python")
> the managed venv <runtime>\\venv (valid once runtime.json is written).

Managed install (download lane, log in logs\\runtime-install.log, every step cancellable, finished
steps are skipped on retry):
  1 disk check            cu128 >= 8 GB, cpu >= 1.5 GB free; warn under OneDrive
  2 uv                    runtime\\uv\\uv.exe from the uv wheel on the PyPI mirror (sha256 checked),
                          fallback: a bundled / already installed uv.exe
  3 python                uv python install 3.12 --install-dir runtime\\python (UV_PYTHON_INSTALL_MIRROR)
  4 venv                  uv venv runtime\\venv --python <that python>
  5 torch wheels          torch + torchvision (cu128 or cpu) downloaded with download() from the
                          PyTorch wheel mirrors (aliyun first), resumable
  6 packages              uv pip install <wheels> open_clip_torch pillow "numpy<2" (PyPI mirror,
                          then pypi.org)
  7 smoke test            start the worker, hello (cu128 without CUDA -> warning)
  8 cleanup               uv cache clean, delete downloads, copy pbi_worker to runtime\\pbi_worker,
                          write runtime.json
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

from .. import __version__
from ..errors import BadInput, Cancelled, Conflict, PbiError
from ..fsutil import now_iso, read_json, write_json
from . import download as dl
from .client import CREATE_NO_WINDOW, WorkerClient, WorkerError, worker_env

log = logging.getLogger(__name__)

VARIANTS = ("cu128", "cpu")
RUNTIME_JSON = "runtime.json"
PROBE_JSON = "python_info.json"
WORKER_PROTOCOL = 1
PREFERRED_TORCH = (2, 11)          # tested with the worker; newer minors are used only if missing
DISK_NEED_MB = {"cu128": 8 * 1024, "cpu": 1536}
DEFAULT_MANIFEST: dict = {
    "schema": 1,
    "python": "3.12",
    "uv": None,                    # {"file","path","size","sha256"} pins a uv wheel; None = newest on the mirror
    "pypi_file_hosts": ["https://mirrors.aliyun.com/pypi/", "https://files.pythonhosted.org/"],
    "wheels": {"cu128": [], "cpu": []},   # pinned torch/torchvision wheels; empty = discover on the mirrors
    "wheel_mirrors": {
        "cu128": ["https://mirrors.aliyun.com/pytorch-wheels/cu128/", "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/",
                  "https://download.pytorch.org/whl/cu128/"],
        "cpu": ["https://mirrors.aliyun.com/pytorch-wheels/cpu/", "https://download.pytorch.org/whl/cpu/"],
    },
    "worker_requirements": ["open_clip_torch==3.3.0", "pillow", "numpy<2"],
}
INSTALL_STAGES = [("check", "检查磁盘空间"), ("uv", "准备 uv"), ("python", "安装 Python 3.12"),
                  ("venv", "创建虚拟环境"), ("torch", "下载 PyTorch"), ("packages", "安装依赖包"),
                  ("test", "测试运行环境"), ("finish", "清理")]
PYPI_FALLBACK = "https://pypi.org/simple/"
PROBE_CODE = (
    "import json,sys,platform\n"
    "out={'python':platform.python_version(),'executable':sys.executable}\n"
    "try:\n"
    " import torch;out['torch']=torch.__version__;out['cuda']=bool(torch.cuda.is_available())\n"
    " out['device_name']=torch.cuda.get_device_name(0) if out['cuda'] else 'CPU'\n"
    "except Exception as e: out['error']='torch: %s: %s'%(type(e).__name__,e)\n"
    "try:\n"
    " import open_clip;out['open_clip']=open_clip.__version__\n"
    "except Exception as e: out.setdefault('error','open_clip: %s: %s'%(type(e).__name__,e))\n"
    "print('PBI_PROBE '+json.dumps(out))\n"
)
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")


def _ver_tuple(v: str) -> tuple[int, ...] | None:
    m = _VERSION_RE.match(v)
    return tuple(int(x or 0) for x in m.groups()) if m else None


def variant_of(torch_version: str | None) -> str | None:
    m = re.search(r"\+(cu\d+|cpu|rocm[\d.]+|xpu)$", torch_version or "")
    if m:
        return m.group(1)
    return None


def _quote_url(url: str) -> str:
    """Percent-encode the path of an URL ("+" -> %2B: object stores read a raw "+" as a space)."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=quote(unquote(parts.path), safe="/@:~!$&'()*,;=")))


def parse_links(page: str, base_url: str) -> list[dict]:
    """[{"file","url","sha256"}] for the <a href> links of a simple-index / directory page."""
    out = []
    for href in re.findall(r"""href\s*=\s*["']([^"']+)["']""", page, flags=re.I):
        href = html.unescape(href)           # aliyun writes "+" as &#43;
        path, _, frag = href.partition("#")
        name = unquote(path.rstrip("/").rsplit("/", 1)[-1])
        if not name.endswith((".whl", ".zip", ".tar.gz")):
            continue
        m = re.search(r"sha256=([0-9a-fA-F]{64})", frag)
        out.append({"file": name, "url": _quote_url(urljoin(base_url, path)),
                    "sha256": m.group(1).lower() if m else None})
    return out


def pick_uv_wheel(files: list[dict]) -> dict | None:
    """Newest stable uv-X.Y.Z-py3-none-win_amd64.whl."""
    best, best_v = None, None
    for f in files:
        m = re.fullmatch(r"uv-(\d+\.\d+\.\d+)-py3-none-win_amd64\.whl", f.get("file", ""))
        if not m or f.get("yanked"):
            continue
        v = _ver_tuple(m.group(1))
        if v and (best_v is None or v > best_v):
            best, best_v = f, v
    return best


def pick_torch_pair(files: list[dict], variant: str, py: str = "cp312") -> tuple[dict, dict] | None:
    """(torch, torchvision) wheels for this variant/Python on win_amd64: the newest torch of the
    preferred minor (else the newest overall) and the torchvision built for it (minor + 15)."""
    pat = re.compile(rf"^(torch|torchvision)-(\d+\.\d+\.\d+)\+{re.escape(variant)}-{py}-{py}-win_amd64\.whl$")
    torch, vision = {}, {}
    for f in files:
        m = pat.match(f.get("file", ""))
        if not m:
            continue
        v = _ver_tuple(m.group(2))
        (torch if m.group(1) == "torch" else vision).setdefault(v, f)
    if not torch:
        return None

    def vision_for(tv: tuple[int, ...]) -> dict | None:
        want_minor = tv[1] + 15 if tv[0] == 2 else None
        cands = [v for v in vision if want_minor is not None and v[0] == 0 and v[1] == want_minor]
        return vision[max(cands)] if cands else None

    order = sorted(torch, reverse=True)
    preferred = [v for v in order if v[:2] == PREFERRED_TORCH] + [v for v in order if v[:2] != PREFERRED_TORCH]
    for tv in preferred:
        vis = vision_for(tv)
        if vis is not None:
            return torch[tv], vis
    return None


class RuntimeManager:
    def __init__(self, runtime_dir: Path, manifest: Path, config, session_factory, logs_dir: Path):
        self.runtime_dir = Path(runtime_dir)
        self.manifest_path = Path(manifest) if manifest else None
        self.config = config
        self.session_factory = session_factory
        self.logs_dir = Path(logs_dir)
        self._lock = threading.Lock()
        self._installing = False
        self._install_error = ""
        self._errors: dict[str, str] = {}     # python path -> last start failure (Chinese)
        self._manifest: dict | None = None

    # ------------------------------------------------------------------------- layout
    @property
    def venv_dir(self) -> Path:
        return self.runtime_dir / "venv"

    @property
    def venv_python(self) -> Path:
        return self.venv_dir / "Scripts" / "python.exe"

    @property
    def uv_exe(self) -> Path:
        return self.runtime_dir / "uv" / "uv.exe"

    @property
    def install_log(self) -> Path:
        return self.logs_dir / "runtime-install.log"

    def manifest(self) -> dict:
        if self._manifest is None:
            data = read_json(self.manifest_path, None) if self.manifest_path else None
            m = json.loads(json.dumps(DEFAULT_MANIFEST))
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, dict) and isinstance(m.get(k), dict):
                        m[k].update(v)
                    elif v is not None:
                        m[k] = v
            self._manifest = m
        return self._manifest

    # ------------------------------------------------------------------------- status
    def python_exe(self) -> tuple[Path | None, str]:
        env = os.environ.get("PBI_WORKER_PYTHON", "").strip().strip('"')
        if env:
            return Path(env), "env"
        cfg = self.config.get("bioclip.python_exe")
        if cfg:
            return Path(cfg), "config"
        if not self._installing and self.venv_python.is_file() and (self.runtime_dir / RUNTIME_JSON).is_file():
            return self.venv_python, "managed"
        return None, ""

    def _probe_cache(self) -> dict:
        data = read_json(self.runtime_dir / PROBE_JSON, {})
        return data if isinstance(data, dict) else {}

    def _remember(self, exe: Path, info: dict) -> None:
        keep = {k: info.get(k) for k in ("python", "torch", "cuda", "device_name", "open_clip", "cuda_version",
                                          "vram_mb", "worker_version") if info.get(k) is not None}
        try:
            st = exe.stat()
            keep["mtime"] = st.st_mtime
        except OSError:
            pass
        keep["checked"] = now_iso()
        data = self._probe_cache()
        data[str(exe)] = keep
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.runtime_dir / PROBE_JSON, data)
        except OSError:
            log.debug("cannot write %s", PROBE_JSON)

    def mark_ok(self, exe: Path, hello: dict) -> None:
        """Called by the engine after a successful worker start."""
        self._errors.pop(str(exe), None)
        self._remember(Path(exe), hello)

    def mark_error(self, exe: Path, message: str) -> None:
        """Called by the engine when the worker cannot run with this Python."""
        self._errors[str(exe)] = message

    def status(self) -> dict:
        """{"state":"none|installing|ready|error","source","python","torch","cuda","device_name","variant",
        "open_clip","managed","installed_at","error"} — cheap (no subprocess)."""
        exe, src = self.python_exe()
        managed = read_json(self.runtime_dir / RUNTIME_JSON, None)
        managed = managed if isinstance(managed, dict) else None
        info: dict = {}
        if src == "managed" and managed:
            info = dict(managed)
        elif exe is not None:
            info = dict(self._probe_cache().get(str(exe)) or {})
        error = ""
        if self._installing:
            state = "installing"
        elif exe is None:
            state = "error" if self._install_error else "none"
            error = self._install_error
        elif not exe.is_file():
            state = "error"
            error = (f"环境变量 PBI_WORKER_PYTHON 指向的文件不存在：{exe}" if src == "env"
                     else f"找不到 Python：{exe}")
        elif str(exe) in self._errors:
            state, error = "error", self._errors[str(exe)]
        else:
            state = "ready"
        torch = info.get("torch")
        return {"state": state, "source": src or None, "python": str(exe) if exe else None,
                "torch": torch, "cuda": info.get("cuda"), "device_name": info.get("device_name"),
                "variant": info.get("variant") or variant_of(torch), "open_clip": info.get("open_clip"),
                "python_version": info.get("python"), "installed_at": info.get("installed_at"),
                "managed": bool(managed) and self.venv_python.is_file(),
                "managed_variant": (managed or {}).get("variant"), "error": error}

    # ------------------------------------------------------------------------- existing python
    def probe(self, exe: str) -> dict:
        """Run `exe -I -c "import torch, open_clip"` -> {"torch","cuda","device_name","open_clip","python"}.
        Raises BadInput with a Chinese reason when the interpreter is unusable."""
        p = self._exe_path(exe)
        try:
            r = subprocess.run([str(p), "-I", "-c", PROBE_CODE], capture_output=True, timeout=180,
                               env=worker_env(), creationflags=CREATE_NO_WINDOW, cwd=str(p.parent))
        except subprocess.TimeoutExpired:
            raise BadInput("这个 Python 在 3 分钟内没有完成检查（import torch 超时）", detail=str(p)) from None
        except OSError as exc:
            raise BadInput(f"无法运行这个 Python：{exc}", detail=str(p)) from None
        line = next((ln for ln in r.stdout.decode("utf-8", "replace").splitlines()[::-1]
                     if ln.startswith("PBI_PROBE ")), None)
        if line is None:
            tail = r.stderr.decode("utf-8", "replace")[-800:]
            raise BadInput("这个文件不像可用的 Python 解释器", detail=tail)
        info = json.loads(line[len("PBI_PROBE "):])
        if info.get("error"):
            raise BadInput(f"这个 Python 缺少 BioCLIP 依赖（需要 torch 和 open_clip_torch）：{info['error']}",
                           detail=str(p))
        self._remember(p, info)
        return {k: info.get(k) for k in ("torch", "cuda", "device_name", "open_clip", "python")}

    def candidates(self, refresh: bool = False) -> list[dict]:
        """Pythons on this computer that already have torch + open_clip (pyfind.discover, cached
        for 10 minutes). The managed venv is left out; the one in use is marked "current"."""
        now = time.monotonic()
        cached = getattr(self, "_cands", None)
        if refresh or cached is None or now - cached[0] > 600:
            from . import pyfind
            try:
                found = pyfind.discover(exclude=[str(self.venv_python)])
            except Exception:  # noqa: BLE001 - only a hint
                log.exception("python discovery failed")
                found = []
            self._cands = cached = (now, found)
        exe, _src = self.python_exe()
        cur = os.path.normcase(str(exe)) if exe else ""
        return [dict(c, current=os.path.normcase(c["python"]) == cur) for c in cached[1]]

    @staticmethod
    def _exe_path(exe: str) -> Path:
        text = str(exe or "").strip().strip('"').strip("'").strip()
        if not text:
            raise BadInput("请填写 python.exe 的路径")
        p = Path(text)
        if p.is_dir():
            for cand in (p / "python.exe", p / "Scripts" / "python.exe"):
                if cand.is_file():
                    p = cand
                    break
        if not p.is_absolute():
            raise BadInput("请填写 python.exe 的完整路径")
        if not p.is_file():
            raise BadInput(f"找不到这个文件：{p}")
        if p.suffix.lower() != ".exe":
            raise BadInput("请选择 python.exe")
        return p

    def validate(self, exe: str | Path, timeout: float = 180) -> dict:
        """Start the real worker with this Python and return its hello (BadInput when it fails)."""
        from ..paths import worker_script
        p = self._exe_path(str(exe))
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        client = WorkerClient(p, worker_script(), self.logs_dir / "worker.log", self.runtime_dir)
        try:
            hello = client.start(timeout=timeout)
        except WorkerError as exc:
            raise BadInput(exc.message, detail=exc.detail) from None
        finally:
            client.stop()
        if not str(hello.get("open_clip") or "").startswith("3."):
            raise BadInput(f"需要 open_clip_torch 3.x，这个 Python 里是 {hello.get('open_clip')}")
        self.mark_ok(p, hello)
        return hello

    def use_python(self, exe: str) -> dict:
        """Validate (worker hello) and store as config.bioclip.python_exe; returns status()."""
        p = self._exe_path(exe)
        self.validate(p)
        self.config.update({"bioclip": {"python_exe": str(p)}})
        log.info("worker python set to %s", p)
        return self.status()

    # ------------------------------------------------------------------------- managed install
    def install(self, variant: str, job) -> dict:
        variant = (variant or "auto").strip().lower()
        if variant == "auto":
            from . import hardware
            variant = hardware.recommend(hardware.detect(self.runtime_dir))["runtime_variant"]
        if variant not in VARIANTS:
            raise BadInput(f"运行环境只能是 cu128 或 cpu：{variant}")
        with self._lock:
            if self._installing:
                raise Conflict("运行环境正在安装")
            self._installing = True
            self._install_error = ""
        try:
            return _Install(self, variant, job).run()
        except Cancelled:
            raise
        except PbiError as exc:
            self._install_error = exc.message
            raise
        except Exception as exc:
            self._install_error = f"安装失败：{type(exc).__name__}: {exc}"
            raise
        finally:
            with self._lock:
                self._installing = False

    @property
    def installing(self) -> bool:
        return self._installing

    def uninstall(self) -> None:
        """Delete the managed venv (and runtime.json, downloads, uv cache, worker copy); keep uv
        and Python."""
        if self._installing:
            raise Conflict("运行环境正在安装，不能卸载")
        for p in (self.runtime_dir / RUNTIME_JSON,):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        for d in (self.venv_dir, self.runtime_dir / "downloads", self.runtime_dir / "uv-cache",
                  self.runtime_dir / "pbi_worker"):
            if d.exists():
                trash = d.with_name(f".trash-{d.name}-{int(time.time())}")
                try:
                    os.replace(d, trash)
                except OSError:
                    trash = d
                shutil.rmtree(trash, ignore_errors=True)
                if trash.exists():
                    raise PbiError(f"有文件正被占用，删不掉：{trash}", code="CONFLICT", status=409)
        self._install_error = ""
        log.info("managed runtime removed")


# ------------------------------------------------------------------------------------- installer
class _Install:
    def __init__(self, rm: RuntimeManager, variant: str, job):
        self.rm, self.variant = rm, variant
        self.job = job or _NullJob()
        self.dir = rm.runtime_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        rm.logs_dir.mkdir(parents=True, exist_ok=True)
        self.man = rm.manifest()
        self.session = rm.session_factory() if rm.session_factory else None

    # -- helpers
    def note(self, text: str) -> None:
        with open(self.rm.install_log, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        log.info("runtime install: %s", text)

    def env(self, extra: dict | None = None) -> dict:
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith("UV_") and k.upper() not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV",
                                                                       "PLANTNET_API_KEY", "BOTAI_API_KEY")}
        env.update(UV_CACHE_DIR=str(self.dir / "uv-cache"), UV_NO_CONFIG="1", UV_NO_PROGRESS="1",
                   UV_HTTP_TIMEOUT="180", NO_COLOR="1", UV_PYTHON_INSTALL_DIR=str(self.dir / "python"))
        proxy = self.rm.config.get("network.proxy") or "system"
        proxy_vars = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
        if proxy == "none":
            for k in proxy_vars:
                env.pop(k, None)
            env["NO_PROXY"] = "*"
        elif proxy == "custom" and self.rm.config.get("network.proxy_url"):
            url = self.rm.config.get("network.proxy_url")
            env.update(HTTP_PROXY=url, HTTPS_PROXY=url)
        env.update(extra or {})
        return env

    def run_cmd(self, cmd: list[str], what: str, env: dict | None = None, timeout: float = 3600) -> None:
        self.note("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        with open(self.rm.install_log, "ab") as fh:
            try:
                p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     cwd=str(self.dir), env=env or self.env(), creationflags=CREATE_NO_WINDOW)
            except OSError as exc:
                raise PbiError(f"{what}失败：{exc}", code="INTERNAL") from None
            t0 = time.monotonic()
            while True:
                try:
                    rc = p.wait(0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if self.job.cancel_requested or time.monotonic() - t0 > timeout:
                    p.terminate()
                    try:
                        p.wait(10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    if self.job.cancel_requested:
                        raise Cancelled()
                    raise PbiError(f"{what}超时", code="DOWNLOAD_FAILED")
        if rc != 0:
            from .client import read_log_tail
            raise PbiError(f"{what}失败（退出码 {rc}），详情见 runtime-install.log", code="DOWNLOAD_FAILED",
                           detail=read_log_tail(self.rm.install_log, 15))

    def get(self, url: str, **kw):
        if self.session is None:
            import requests
            self.session = requests.Session()
        return self.session.get(url, timeout=kw.pop("timeout", 30), **kw)

    # -- steps
    def run(self) -> dict:
        job, v = self.job, self.variant
        if hasattr(job, "plan"):
            job.plan(INSTALL_STAGES)
        self.note(f"=== install runtime variant={v} app={__version__}")
        try:
            (self.dir / RUNTIME_JSON).unlink()
        except FileNotFoundError:
            pass
        try:
            self.check_disk()
            uv = self.ensure_uv()
            py = self.ensure_python(uv)
            self.ensure_venv(uv, py)
            if not self.packages_ok():
                wheels = self.download_wheels()
                self.install_packages(uv, wheels)
            hello = self.smoke_test()
            return self.finish(uv, hello)
        except Cancelled:
            self.note("cancelled")
            raise
        except PbiError as exc:
            self.note(f"FAILED: {exc.code} {exc.message} {exc.detail}")
            raise
        finally:
            if self.session is not None:
                try:
                    self.session.close()
                except Exception:  # noqa: BLE001
                    pass

    def check_disk(self) -> None:
        self.job.stage("check", "检查磁盘空间", total=1)
        need = DISK_NEED_MB[self.variant]
        free = shutil.disk_usage(self.dir).free // (1024 * 1024)
        if free < need:
            raise PbiError(f"磁盘空间不足：安装 {self.variant} 运行环境需要约 {need / 1024:.1f} GB，"
                           f"剩余 {free / 1024:.1f} GB（可以在设置里把运行环境目录改到其他磁盘）",
                           code="DISK_FULL", detail=str(self.dir))
        roots = [os.environ.get(k) for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")]
        low = str(self.dir).lower()
        if "onedrive" in low or any(r and low.startswith(r.lower()) for r in roots):
            self.job.warn("运行环境目录在 OneDrive 里：同步几 GB 的小文件会很慢，建议在设置里改到 OneDrive 之外")
        self.job.progress(1)

    def ensure_uv(self) -> Path:
        job = self.job
        job.stage("uv", "准备 uv", total=None)
        uv = self.rm.uv_exe
        if uv.is_file() and self._uv_works(uv):
            self.note(f"uv present: {uv}")
            return uv
        errors = []
        try:
            wheel = self._fetch_uv_wheel()
            self._extract_uv(wheel, uv)
            if self._uv_works(uv):
                return uv
            errors.append("uv.exe 无法运行")
        except Cancelled:
            raise
        except PbiError as exc:
            errors.append(exc.message)
            self.note(f"uv wheel failed: {exc.message} {exc.detail}")
        for cand in self._bundled_uv():
            if self._uv_works(cand):
                self.note(f"using fallback uv: {cand}")
                return cand
        raise PbiError("无法获取 uv（用来安装 Python 和依赖包）", code="DOWNLOAD_FAILED", detail="; ".join(errors))

    def _uv_works(self, uv: Path) -> bool:
        try:
            r = subprocess.run([str(uv), "--version"], capture_output=True, timeout=30,
                               creationflags=CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            return False
        if r.returncode == 0:
            self.note(f"{uv}: {r.stdout.decode('utf-8', 'replace').strip()}")
        return r.returncode == 0

    @staticmethod
    def _bundled_uv() -> list[Path]:
        from ..paths import resource
        cands = [resource("uv.exe"), Path(sys.executable).resolve().parent / "uv.exe"]
        which = shutil.which("uv")
        if which:
            cands.append(Path(which))
        cands.append(Path.home() / ".local" / "bin" / "uv.exe")
        return [c for c in dict.fromkeys(cands) if c.is_file()]

    def _fetch_uv_wheel(self) -> Path:
        pin = self.man.get("uv") or {}
        downloads = self.dir / "downloads"
        if pin.get("file") and pin.get("path") and pin.get("sha256") and len(str(pin["sha256"])) == 64:
            urls = [h.rstrip("/") + "/" + str(pin["path"]).lstrip("/") for h in self.man.get("pypi_file_hosts") or []]
            info = {"file": pin["file"], "urls": urls, "sha256": pin["sha256"], "size": pin.get("size") or None}
        else:
            info = self._find_uv_on_index()
        self.note(f"uv wheel: {info['file']}")
        return dl.download(info["urls"], downloads / info["file"], size=info.get("size"), sha256=info.get("sha256"),
                           job=self.job, session=self.session, label=info["file"])

    def _find_uv_on_index(self) -> dict:
        indexes = [self.rm.config.get("network.pypi_index") or "", PYPI_FALLBACK]
        errors = []
        for idx in dict.fromkeys(i for i in indexes if i):
            url = idx.rstrip("/") + "/uv/"
            try:
                r = self.get(url, headers={"Accept": "application/vnd.pypi.simple.v1+json, text/html;q=0.5"})
                if r.status_code != 200:
                    errors.append(f"{url}: HTTP {r.status_code}")
                    continue
                if "json" in r.headers.get("Content-Type", ""):
                    data = r.json()
                    files = [{"file": f.get("filename", ""), "url": urljoin(url, f.get("url", "")),
                              "sha256": (f.get("hashes") or {}).get("sha256"), "size": f.get("size"),
                              "yanked": bool(f.get("yanked"))} for f in data.get("files") or []]
                else:
                    files = parse_links(r.text, url)
            except Exception as exc:  # noqa: BLE001 - try the next index
                errors.append(f"{url}: {type(exc).__name__}: {exc}")
                continue
            best = pick_uv_wheel(files)
            if best:
                return {"file": best["file"], "urls": [best["url"]], "sha256": best.get("sha256"),
                        "size": best.get("size")}
            errors.append(f"{url}: 没有 Windows 版 uv")
        raise PbiError("在 PyPI 镜像上找不到 uv", code="DOWNLOAD_FAILED", detail="; ".join(errors))

    def _extract_uv(self, wheel: Path, dest: Path) -> None:
        try:
            with zipfile.ZipFile(wheel) as z:
                member = next((n for n in z.namelist() if re.fullmatch(r"uv-[^/]+\.data/scripts/uv\.exe", n)), None)
                if member is None:
                    raise PbiError("uv 安装包里没有 uv.exe", code="CHECKSUM", detail=str(wheel))
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".tmp")
                with z.open(member) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                os.replace(tmp, dest)
        except zipfile.BadZipFile:
            wheel.unlink(missing_ok=True)
            raise PbiError("uv 安装包损坏，已删除，请重试", code="CHECKSUM", detail=str(wheel)) from None

    def _find_python(self) -> Path | None:
        root = self.dir / "python"
        cands = sorted(root.glob("cpython-3.12*/python.exe"), reverse=True)
        return cands[0] if cands else None

    def ensure_python(self, uv: Path) -> Path:
        self.job.stage("python", "安装 Python 3.12", total=None)
        py = self._find_python()
        if py:
            self.note(f"python present: {py}")
            return py
        self.job.progress(message="正在下载 Python 3.12…")
        cmd = [str(uv), "python", "install", str(self.man.get("python") or "3.12"), "--install-dir",
               str(self.dir / "python"), "--no-bin", "--no-registry"]
        mirror = self.rm.config.get("network.python_mirror")
        try:
            self.run_cmd(cmd, "安装 Python", env=self.env({"UV_PYTHON_INSTALL_MIRROR": mirror} if mirror else None))
        except PbiError as exc:
            if exc.code == "CANCELLED" or not mirror:
                raise
            self.note("retrying python install without the mirror")
            self.run_cmd(cmd, "安装 Python")
        py = self._find_python()
        if not py:
            raise PbiError("Python 安装完成，但找不到 python.exe", code="INTERNAL", detail=str(self.dir / "python"))
        return py

    def ensure_venv(self, uv: Path, py: Path) -> None:
        self.job.stage("venv", "创建虚拟环境", total=None)
        vpy = self.rm.venv_python
        cfg = self.rm.venv_dir / "pyvenv.cfg"
        if vpy.is_file() and cfg.is_file() and "3.12" in cfg.read_text(encoding="utf-8", errors="replace"):
            self.note("venv present")
            return
        self.run_cmd([str(uv), "venv", str(self.rm.venv_dir), "--python", str(py), "--no-project", "--clear"],
                     "创建虚拟环境")
        if not vpy.is_file():
            raise PbiError("虚拟环境创建失败", code="INTERNAL", detail=str(self.rm.venv_dir))

    def _installed_versions(self) -> dict[str, str]:
        """{normalized name: version} of the venv, read from its dist-info folders (no subprocess)."""
        out = {}
        site = self.rm.venv_dir / "Lib" / "site-packages"
        if site.is_dir():
            for d in site.glob("*.dist-info"):
                m = re.match(r"^(.+?)-([^-]+)\.dist-info$", d.name)
                if m:
                    out[m.group(1).lower().replace("-", "_")] = m.group(2)
        return out

    def packages_ok(self) -> bool:
        have = self._installed_versions()
        torch_v = have.get("torch", "")
        ok = (variant_of(torch_v) == self.variant and "torchvision" in have and "open_clip_torch" in have
              and "pillow" in have and "numpy" in have)
        if ok:
            self.note(f"packages present: torch {torch_v}, open_clip_torch {have.get('open_clip_torch')}")
        return ok

    def download_wheels(self) -> list[Path]:
        job = self.job
        pinned = [w for w in (self.man.get("wheels") or {}).get(self.variant) or []
                  if isinstance(w, dict) and w.get("file") and w.get("size") and len(str(w.get("sha256") or "")) == 64]
        mirrors = list((self.man.get("wheel_mirrors") or {}).get(self.variant) or [])
        if len(pinned) >= 2:
            wheels = [{"file": w["file"], "size": int(w["size"]), "sha256": w["sha256"]} for w in pinned]
        else:
            wheels = self._discover_wheels(mirrors)
        for w in wheels:
            w.setdefault("urls", [m.rstrip("/") + "/" + quote(w["file"]) for m in mirrors])
        total = sum(int(w.get("size") or 0) for w in wheels)
        job.stage("torch", "下载 PyTorch", total=round(total / 2**20) if total else None)
        out, base = [], 0
        for w in wheels:
            def report(done, size, base=base, name=w["file"]):
                job.progress(done=round((base + done) / 2**20),
                             message=f"下载 {name.split('-')[0]}：{done / 2**20:.0f}"
                                     + (f"/{size / 2**20:.0f}" if size else "") + " MB")
            path = dl.download(w["urls"], self.dir / "downloads" / w["file"], size=w.get("size"),
                               sha256=w.get("sha256"), job=job, session=self.session, progress=report,
                               label=w["file"])
            base += path.stat().st_size
            out.append(path)
        return out

    def _discover_wheels(self, mirrors: list[str]) -> list[dict]:
        """Find torch + torchvision on the wheel mirrors (flat directory pages or PEP 503 indexes)."""
        errors = []
        found: tuple[dict, dict] | None = None
        hashes: dict[str, str] = {}
        for m in mirrors:
            base = m.rstrip("/") + "/"
            files: list[dict] = []
            for page in (base, base + "torch/", base + "torchvision/"):
                try:
                    r = self.get(page)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{page}: {type(exc).__name__}")
                    continue
                if r.status_code == 200:
                    files += parse_links(r.text, page)
                if page == base and pick_torch_pair(files, self.variant):
                    break
            for f in files:
                if f.get("sha256"):
                    hashes.setdefault(f["file"], f["sha256"])
            pair = pick_torch_pair(files, self.variant)
            if pair and found is None:
                found = pair
                self.note(f"wheels on {base}: {pair[0]['file']}, {pair[1]['file']}")
            if found and all(hashes.get(f["file"]) for f in found):
                break
            if not pair:
                errors.append(f"{base}: 没有找到 {self.variant} 版 torch")
        if not found:
            raise PbiError(f"在 PyTorch 镜像上找不到 {self.variant} 版 torch", code="DOWNLOAD_FAILED",
                           detail="; ".join(errors[-6:]))
        out = []
        for f in found:
            size = None
            for m in mirrors:
                try:
                    h = self.session.head(m.rstrip("/") + "/" + quote(f["file"]), timeout=30, allow_redirects=True) \
                        if self.session is not None else None
                    if h is not None and h.status_code == 200 and h.headers.get("Content-Length", "").isdigit():
                        size = int(h.headers["Content-Length"])
                        break
                except Exception:  # noqa: BLE001
                    continue
            urls = [f["url"]] + [m.rstrip("/") + "/" + quote(f["file"]) for m in mirrors]
            out.append({"file": f["file"], "size": size, "sha256": hashes.get(f["file"]),
                        "urls": list(dict.fromkeys(urls))})
        return out

    def install_packages(self, uv: Path, wheels: list[Path]) -> None:
        self.job.stage("packages", "安装依赖包", total=None)
        self.job.progress(message="正在安装 torch、open_clip 等依赖包…")
        reqs = list(self.man.get("worker_requirements") or DEFAULT_MANIFEST["worker_requirements"])
        indexes = [self.rm.config.get("network.pypi_index") or "", PYPI_FALLBACK]
        last: PbiError | None = None
        for idx in dict.fromkeys(i for i in indexes if i):
            cmd = [str(uv), "pip", "install", "--python", str(self.rm.venv_python), *map(str, wheels), *reqs,
                   "--index-url", idx]
            try:
                self.run_cmd(cmd, "安装依赖包")
                return
            except PbiError as exc:
                if exc.code == "CANCELLED":
                    raise
                last = exc
                self.note(f"pip install via {idx} failed; trying the next index")
        raise last or PbiError("安装依赖包失败", code="DOWNLOAD_FAILED")

    def smoke_test(self) -> dict:
        from ..paths import worker_script
        self.job.stage("test", "测试运行环境", total=1)
        self.job.check()
        client = WorkerClient(self.rm.venv_python, worker_script(), self.rm.logs_dir / "worker.log", self.dir)
        try:
            hello = client.start(timeout=300)
        except WorkerError as exc:
            raise PbiError(f"运行环境装好了，但 BioCLIP worker 无法启动：{exc.message}", code=exc.code,
                           detail=exc.detail) from None
        finally:
            client.stop()
        self.note(f"hello: {json.dumps(hello, ensure_ascii=False)}")
        if self.variant == "cu128" and not hello.get("cuda"):
            self.job.warn("已安装 GPU（cu128）版，但检测不到可用的 CUDA：显卡驱动可能过旧。可以更新驱动，或改装 CPU 版运行环境。")
        self.job.progress(1)
        return hello

    def finish(self, uv: Path, hello: dict) -> dict:
        self.job.stage("finish", "清理", total=1)
        try:
            self.run_cmd([str(uv), "cache", "clean"], "清理 uv 缓存", timeout=600)
        except PbiError as exc:
            if exc.code == "CANCELLED":
                raise
            self.note(f"cache clean failed: {exc.message}")
        shutil.rmtree(self.dir / "downloads", ignore_errors=True)
        worker_copy = self.copy_worker()
        info = {"variant": self.variant, "python": hello.get("python"), "torch": hello.get("torch"),
                "open_clip": hello.get("open_clip"), "cuda": bool(hello.get("cuda")),
                "device_name": hello.get("device_name"), "installed_at": now_iso(),
                "worker_protocol": hello.get("protocol", WORKER_PROTOCOL),
                "worker_version": hello.get("worker_version"), "worker_copy": worker_copy,
                "app_version": __version__}
        write_json(self.dir / RUNTIME_JSON, info)
        self.rm.mark_ok(self.rm.venv_python, hello)
        self.job.progress(1, message="运行环境已安装")
        self.note(f"done: {json.dumps(info, ensure_ascii=False)}")
        return dict(info, python_exe=str(self.rm.venv_python))

    def copy_worker(self) -> str:
        """Copy the app's pbi_worker package to <runtime>\\pbi_worker (no __pycache__), so the
        managed runtime can run the worker on its own (diagnostics, `python run_worker.py`).
        The app itself always starts the bundled script, which matches its version."""
        from ..paths import worker_script
        src = worker_script().parent
        dst = self.dir / "pbi_worker"
        if not (src / "run_worker.py").is_file():
            self.note(f"worker package not found at {src}; not copied")
            return ""
        tmp = self.dir / ".pbi_worker.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log"))
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
        self.note(f"worker copied to {dst}")
        return str(dst / "run_worker.py")


class _NullJob:
    cancel_requested = False

    def plan(self, *a): pass
    def stage(self, *a, **k): pass
    def progress(self, *a, **k): pass
    def warn(self, msg): log.warning("%s", msg)
    def check(self): pass
