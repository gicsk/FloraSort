"""Application context (SPEC 3.4): builds every service in dependency order, starts the local
server and runs the GUI shell.

Constructor signatures called by build_context (taken from SPEC section 5; the integrator should
verify each owner's class matches):

    Quota(path: Path)                                                    # C  florasort/quota.py
    Wcvp(db_path: Path)                                                  # B  florasort/names/wcvp.py
    Gbif(kv: KvCache, session_factory, online: bool)                     # B  florasort/names/gbif.py
    INat(kv: KvCache, session_factory, enabled: bool)                    # B  florasort/names/inat.py
    PlantNetClient(secrets, kv: KvCache, quota: Quota, session_factory)  # C  florasort/sources/plantnet.py
    BotAIClient(secrets, kv: KvCache, quota: Quota, session_factory)     # C  florasort/sources/botai.py
    NameResolver(wcvp, gbif, inat, kv, family_zh: dict, botai=None)      # B  florasort/names/resolver.py
    Library(root: Path, resolver: NameResolver, config: Config)          # B  florasort/library.py
    ChecklistStore(root: Path, resolver, library, config)                # B  florasort/checklists.py
    LayerStore(root: Path)                                               # C  florasort/layers.py
    ModelManager(models_dir: Path, registry: Path, config, session_factory)            # D  bioclip/models.py
    RuntimeManager(runtime_dir: Path, manifest: Path, config, session_factory, logs_dir: Path)  # D  bioclip/runtime.py
    BioclipEngine(models, runtime, paths: Paths, config)                 # D  florasort/bioclip/engine.py
    BatchStore(root: Path)                                               # C  florasort/batches.py
    BatchRunner(ctx: AppContext)                                         # C  florasort/pipeline.py

Arguments used: roots are paths.library / paths.checklists / paths.layers / paths.batches;
registry = resource("models.json"); manifest = resource("runtime_manifest.json");
family_zh = resource("family_zh.json") parsed (or {}); wcvp db = resource("wcvp.sqlite");
session_factory = zero-arg callable returning net.session(config).

A component whose module is missing or whose constructor fails is replaced by a Placeholder (falsy;
any attribute access raises PbiError 503) so `florasort-cli serve` and the UI still start; the reasons are
listed in ctx.unavailable and in GET /api/status. build_context(strict=True) re-raises instead.
"""
from __future__ import annotations

import argparse
import base64
import importlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import requests

from . import APP_NAME, __version__, logs, net
from .cache import KvCache
from .config import Config
from .errors import PbiError
from .fsutil import now_iso, read_json, write_json
from .jobs import JobManager
from .paths import Paths, resource
from .secrets import SecretStore

if TYPE_CHECKING:  # owners' classes, imported lazily at runtime
    from .batches import BatchStore
    from .bioclip.engine import BioclipEngine
    from .bioclip.models import ModelManager
    from .bioclip.runtime import RuntimeManager
    from .checklists import ChecklistStore
    from .layers import LayerStore
    from .library import Library
    from .names.resolver import NameResolver
    from .names.wcvp import Wcvp
    from .pipeline import BatchRunner
    from .quota import Quota
    from .names.latin import LatinNames
    from .sources.baidu import BaiduClient
    from .sources.botai import BotAIClient
    from .sources.plantnet import PlantNetClient

log = logging.getLogger(__name__)


class ComponentUnavailable(PbiError, AttributeError):
    """Raised by Placeholder attribute access; an AttributeError too, so hasattr() is False."""


class Placeholder:
    """Stands in for a component that could not be built. Falsy; any use raises PbiError(503)."""

    available = False

    def __init__(self, name: str, reason: str):
        self._name = name
        self._reason = reason

    def __bool__(self) -> bool:
        return False

    def __getattr__(self, attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        raise ComponentUnavailable(f"组件“{self._name}”暂不可用", code="INTERNAL", status=503,
                                   detail=self._reason)

    def __repr__(self) -> str:
        return f"<Placeholder {self._name}: {self._reason}>"


class ShellBridge:
    """What the window / browser shells provide to the server (pick_folder, focus, quit)."""

    def pick_folder(self, title: str, initial: str | None) -> str | None:  # pragma: no cover
        raise NotImplementedError

    def focus(self) -> None:  # pragma: no cover
        pass

    def quit(self) -> None:  # pragma: no cover
        pass


@dataclass
class AppContext:
    mode: str                    # "window" | "browser" | "headless"
    paths: Paths
    config: Config
    secrets: SecretStore
    kv: KvCache
    jobs: JobManager
    quota: "Quota"
    wcvp: "Wcvp"
    names: "NameResolver"
    checklists: "ChecklistStore"
    library: "Library"
    layers: "LayerStore"
    models: "ModelManager"
    runtime: "RuntimeManager"
    engine: "BioclipEngine"
    plantnet: "PlantNetClient"
    botai: "BotAIClient"
    batches: "BatchStore"
    runner: "BatchRunner"
    shell: "ShellBridge | None" = None
    # runtime state (not part of the frozen field list above)
    unavailable: dict = field(default_factory=dict)
    debug: bool = False
    server: Any = None
    port: int = 0
    token: str = ""
    started: str = ""
    stop_event: threading.Event = field(default_factory=threading.Event)
    last_heartbeat: float = field(default_factory=time.monotonic)
    sessions: Any = None         # net.SharedSessions of the API clients (closed at shutdown)
    baidu: "BaiduClient | Any" = None       # 百度植物识别 (optional, needs its own keys)
    latin: "LatinNames | Any" = None        # Chinese plant names -> scientific names, for Baidu's answers
    llm: Any = None              # sources.llm.LlmClient (LLM 复核; optional, experimental)
    _shut: bool = False

    def http(self) -> requests.Session:
        """A new Session configured from the current settings."""
        return net.session(self.config)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def auth_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/auth?t={self.token}"

    def request_quit(self) -> None:
        """Ask the running shell / serve loop to exit; it then calls shutdown()."""
        self.stop_event.set()
        if self.shell is not None:
            try:
                self.shell.quit()
            except Exception:
                log.exception("shell.quit failed")


# -- construction ------------------------------------------------------------------------------
_SERVICE_FIELDS = ("quota", "wcvp", "names", "checklists", "library", "layers", "models", "runtime",
                   "engine", "plantnet", "botai", "batches", "runner", "llm", "baidu", "latin")


def _component(name: str, overrides: dict, unavailable: dict, strict: bool, module: str, cls: str,
               *args, **kwargs):
    """Build one owner's component: override > import + construct > Placeholder."""
    if name in overrides:
        value = overrides[name]
        return value() if isinstance(value, type) else value
    try:
        klass = getattr(importlib.import_module(f"florasort.{module}"), cls)
        return klass(*args, **kwargs)
    except Exception as exc:
        if strict:
            raise
        reason = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ImportError):
            log.warning("component %s unavailable (%s)", name, reason)
        else:
            log.exception("component %s failed to start", name)
        unavailable[name] = reason
        return Placeholder(name, reason)


def build_context(home: str | None = None, mode="window", *, strict: bool = False,
                  **overrides) -> AppContext:
    """Construct every service in dependency order. `overrides` inject objects by field name
    (e.g. plantnet=FakePlantNet()); a class is instantiated without arguments, except `runner`,
    which gets the context."""
    unknown = set(overrides) - set(AppContext.__dataclass_fields__) - {"gbif", "inat"}
    if unknown:
        raise TypeError(f"unknown build_context overrides: {sorted(unknown)}")
    paths: Paths = overrides.pop("paths", None) or Paths.resolve(home)
    config: Config = overrides.pop("config", None) or Config(paths.config_file)
    paths = paths.apply_overrides(config)
    paths.ensure()
    secrets: SecretStore = overrides.pop("secrets", None) or SecretStore(paths.secrets_file)
    logs.set_secret_source(secrets.values)
    kv: KvCache = overrides.pop("kv", None) or KvCache(paths.cache / "cache.sqlite")
    jobs: JobManager = overrides.pop("jobs", None) or JobManager()
    sf = net.session_factory(config)            # downloads: a fresh session each
    api_sf = net.SharedSessions(config)         # API clients: connections reused per thread
    un: dict[str, str] = {}

    def comp(name, module, cls, *a, **kw):
        return _component(name, overrides, un, strict, module, cls, *a, **kw)

    quota = comp("quota", "quota", "Quota", paths.quota_file)
    wcvp = comp("wcvp", "names.wcvp", "Wcvp", resource("wcvp.sqlite"))
    gbif = comp("gbif", "names.gbif", "Gbif", kv, api_sf, online=bool(config.get("names.gbif_online", True)))
    inat = comp("inat", "names.inat", "INat", kv, api_sf, enabled=bool(config.get("names.inat_zh", True)))
    plantnet = comp("plantnet", "sources.plantnet", "PlantNetClient", secrets, kv, quota, api_sf)
    botai = comp("botai", "sources.botai", "BotAIClient", secrets, kv, quota, api_sf)
    baidu = comp("baidu", "sources.baidu", "BaiduClient", secrets, kv, quota, api_sf)
    llm = comp("llm", "sources.llm", "LlmClient", secrets, kv, config, api_sf, tmp_root=paths.cache / "llm_tmp")
    family_zh = read_json(resource("family_zh.json"), {}) or {}
    names = comp("names", "names.resolver", "NameResolver", wcvp, gbif, inat, kv, family_zh, botai=botai)
    latin = comp("latin", "names.latin", "LatinNames", names, kv, api_sf)
    library = comp("library", "library", "Library", paths.library, names, config)
    checklists = comp("checklists", "checklists", "ChecklistStore", paths.checklists, names, library, config)
    if library is not None and checklists is not None and hasattr(checklists, "cn_pairs"):
        try:   # folders named only in Chinese are looked up in the imported checklists
            library.cn_lookup = checklists.cn_pairs
        except AttributeError:
            pass
    layers = comp("layers", "layers", "LayerStore", paths.layers)
    models = comp("models", "bioclip.models", "ModelManager", paths.models, resource("models.json"), config, sf)
    runtime = comp("runtime", "bioclip.runtime", "RuntimeManager", paths.runtime,
                   resource("runtime_manifest.json"), config, sf, paths.logs)
    engine = comp("engine", "bioclip.engine", "BioclipEngine", models, runtime, paths, config)
    batches = comp("batches", "batches", "BatchStore", paths.batches)
    if batches:
        batches.simplify_cn = lambda: bool(config.get("names.simplify_cn", True))
        try:
            from .transfer import recover
            recover(batches)
        except Exception:
            log.exception("cannot put interrupted batch records right")

    ctx = AppContext(mode=mode, paths=paths, config=config, secrets=secrets, kv=kv, jobs=jobs,
                     quota=quota, wcvp=wcvp, names=names, checklists=checklists, library=library,
                     layers=layers, models=models, runtime=runtime, engine=engine, plantnet=plantnet,
                     botai=botai, batches=batches, runner=None, shell=overrides.pop("shell", None), llm=llm,
                     baidu=baidu, latin=latin)
    ctx.sessions = api_sf
    runner = overrides.pop("runner", None)
    if runner is None:
        runner = _component("runner", {}, un, strict, "pipeline", "BatchRunner", ctx)
    elif isinstance(runner, type):
        runner = runner(ctx)
    ctx.runner = runner
    for key, value in overrides.items():  # remaining context fields, e.g. debug=True
        if key not in _SERVICE_FIELDS + ("gbif", "inat"):
            setattr(ctx, key, value)
    ctx.unavailable = un
    return ctx


# -- server lifecycle ------------------------------------------------------------------------------
def new_token() -> str:
    """Equivalent of secrets.token_urlsafe(32) (the stdlib name is shadowed inside this package)."""
    return base64.urlsafe_b64encode(os.urandom(32)).rstrip(b"=").decode("ascii")


def start_server(ctx: AppContext, port: int = 0) -> AppContext:
    """Bind 127.0.0.1:<port> (0 = random), build the Bottle app, serve it in a thread and write
    run/server.json. Fills ctx.server / ctx.port / ctx.token / ctx.started."""
    from .server.app import create_app
    from .server.wsgi import serve

    server, bound = serve(None, port=port)
    token = new_token()
    logs.add_secret(token)
    server.set_app(create_app(ctx, token, bound))
    ctx.server, ctx.port, ctx.token, ctx.started = server, bound, token, now_iso()
    ctx.last_heartbeat = time.monotonic()
    write_json(ctx.paths.server_json, {"app": APP_NAME, "port": bound, "token": token, "pid": os.getpid(),
                                       "mode": ctx.mode, "started": ctx.started})
    log.info("%s %s serving on 127.0.0.1:%d (mode %s, data %s)", APP_NAME, __version__, bound,
             ctx.mode, ctx.paths.root)
    return ctx


def shutdown(ctx: AppContext) -> None:
    """jobs.cancel_all() -> engine.shutdown() -> stop the server -> remove server.json. Idempotent."""
    if ctx._shut:
        return
    ctx._shut = True
    ctx.stop_event.set()
    try:
        ctx.jobs.cancel_all()
    except Exception:
        log.exception("cancel_all failed")
    if ctx.llm and hasattr(ctx.llm, "cancel"):           # CLI calls may run for minutes
        try:
            ctx.llm.cancel()
        except Exception:
            log.exception("stopping the LLM calls failed")
    if ctx.engine:
        try:
            ctx.engine.shutdown()
        except Exception:
            log.exception("engine shutdown failed")
    deadline = time.monotonic() + 6                       # let cancelled batches save what they have
    for job in ctx.jobs.list(active_only=True):
        job.wait(max(0.0, deadline - time.monotonic()))
    if ctx.baidu and hasattr(ctx.baidu, "drain"):         # photos under way are paid for: keep their answers
        ctx.baidu.drain(deadline - time.monotonic())
    if ctx.server is not None:
        try:
            ctx.server.shutdown()
            ctx.server.server_close()
        except Exception:
            log.exception("server stop failed")
    try:
        info = read_json(ctx.paths.server_json, {}) or {}
        if info.get("pid") == os.getpid():
            ctx.paths.server_json.unlink()
    except OSError:
        pass
    if ctx.sessions is not None:                         # pooled HTTP connections
        try:
            ctx.sessions.close_all()
        except Exception:
            log.exception("closing HTTP sessions failed")
    for store in (ctx.kv, getattr(ctx, "wcvp", None)):   # release the SQLite files
        try:
            if store is not None:
                store.close()
        except Exception:
            pass
    log.info("shutdown complete")


# -- GUI ---------------------------------------------------------------------------------------------
def _message_box(text: str, title: str = APP_NAME) -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x40 | 0x40000)  # MB_ICONINFORMATION | MB_TOPMOST
    except Exception:
        pass


def run_gui(argv) -> int:
    """FloraSort.exe: single instance -> context -> server -> window (or browser fallback)."""
    ap = argparse.ArgumentParser(prog="FloraSort", add_help=True)
    ap.add_argument("--browser", action="store_true", help="用 Edge 应用窗口或默认浏览器代替内置窗口")
    ap.add_argument("--home", help="数据目录")
    ap.add_argument("--debug", action="store_true")
    args, _unknown = ap.parse_known_args(argv)

    from .shell import instance

    paths = Paths.resolve(args.home)
    if not instance.acquire():
        if instance.notify_existing(paths):                          # its window is in front now
            if (read_json(paths.server_json, {}) or {}).get("app") == APP_NAME:
                return 0
            _message_box("测试版 PlantBatchID 还开着。请先关闭它，再启动 FloraSort。")      # the test versions: write no "app"
            return 1
        _message_box("FloraSort（或改名前的 PlantBatchID）已经在运行，请先关闭它。")
        return 1

    from .shell import window as shell_window

    use_window = not args.browser
    if use_window and not shell_window.webview2_available():
        use_window = False
    try:
        secrets = SecretStore(paths.secrets_file)
        logs.setup(paths, secrets, debug=args.debug)   # before building, so startup problems are logged
        ctx = build_context(args.home, mode="window" if use_window else "browser", paths=paths,
                            secrets=secrets, debug=args.debug)
    except Exception as exc:
        log.exception("startup failed")
        _message_box(f"FloraSort 启动失败：{exc}")
        return 1
    if not args.browser and ctx.config.get("ui.mode") == "browser":
        use_window, ctx.mode = False, "browser"
    if ctx.unavailable:
        log.warning("running without: %s", ", ".join(sorted(ctx.unavailable)))
    try:
        start_server(ctx)
        if use_window:
            try:
                shell_window.run_window(ctx.auth_url, ctx, debug=args.debug)
            except Exception:
                log.exception("window shell failed, falling back to the browser")
                if not ctx.stop_event.is_set():
                    ctx.mode = "browser"
                    from .shell import browser
                    browser.run_browser(ctx.auth_url, ctx)
        else:
            from .shell import browser
            browser.run_browser(ctx.auth_url, ctx)
        return 0
    except Exception as exc:
        log.exception("fatal error")
        _message_box(f"FloraSort 出错退出：{exc}")
        return 1
    finally:
        shutdown(ctx)
        logs.shutdown()


def gui_main() -> None:  # console_scripts-style entry
    import sys
    sys.exit(run_gui(sys.argv[1:]))
