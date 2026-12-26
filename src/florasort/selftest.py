"""`florasort-cli selftest` (SPEC 10): release acceptance checks that run without network or GPU.

Each check returns a short detail string or raises; the run never touches the user's data
directory (the server check uses a temporary PBI_HOME).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import pkgutil
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from typing import Callable

from . import __version__

log = logging.getLogger(__name__)


def check_imports() -> str:
    import florasort
    failed, n = [], 0
    onerror = lambda name: failed.append(f"{name}: {sys.exc_info()[1]!r}")  # noqa: E731
    for mod in pkgutil.walk_packages(florasort.__path__, "florasort.", onerror=onerror):
        if mod.name.endswith("__main__"):
            continue
        n += 1
        try:
            importlib.import_module(mod.name)
        except Exception as exc:
            failed.append(f"{mod.name}: {type(exc).__name__}: {exc}")
    if failed:
        raise RuntimeError("; ".join(failed))
    return f"{n} modules"


def check_no_torch() -> str:
    for name in ("torch", "open_clip", "pandas"):
        if importlib.util.find_spec(name) is not None:
            raise RuntimeError(f"{name} is importable in the main app")
    return "torch / open_clip / pandas absent"


def check_wcvp() -> str:
    from .names.wcvp import Wcvp
    from .paths import resource
    db = Wcvp(resource("wcvp.sqlite"))
    if not db.available:
        raise RuntimeError(f"wcvp.sqlite missing at {resource('wcvp.sqlite')}")
    hit = db.lookup("Ficus hirta")
    if not hit:
        raise RuntimeError("lookup('Ficus hirta') returned nothing")
    return f"Ficus hirta -> {hit.get('name')} ({hit.get('family')})"


def check_manifests() -> str:
    from .paths import resource
    out = []
    for name in ("models.json", "runtime_manifest.json"):
        with open(resource(name), encoding="utf-8") as fh:
            json.load(fh)
        out.append(name)
    return ", ".join(out)


def check_images() -> str:
    from PIL import Image
    from .paths import resource
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError as exc:
        raise RuntimeError(f"pillow_heif unavailable: {exc}") from None
    sizes = []
    for name in ("sample.jpg", "sample.heic"):
        with Image.open(resource(name)) as im:
            im.load()
            sizes.append(f"{name} {im.size[0]}x{im.size[1]}")
    return ", ".join(sizes)


def check_dpapi() -> str:
    from .secrets import dpapi_protect, dpapi_unprotect
    data = "FloraSort 自检 ✓".encode("utf-8")
    if dpapi_unprotect(dpapi_protect(data)) != data:
        raise RuntimeError("DPAPI round trip mismatch")
    return "ok"


def check_server() -> str:
    from .app import build_context, shutdown, start_server
    with tempfile.TemporaryDirectory(prefix="pbi-selftest-") as home:
        ctx = build_context(home, mode="headless")
        try:
            start_server(ctx)
            url = f"http://127.0.0.1:{ctx.port}/api/status"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(urllib.request.Request(url, headers={"X-PBI-Token": ctx.token}), timeout=10) as r:
                if r.status != 200:
                    raise RuntimeError(f"/api/status with token -> {r.status}")
                json.loads(r.read())
            try:
                opener.open(url, timeout=10)
                raise RuntimeError("/api/status without token was not rejected")
            except urllib.error.HTTPError as exc:
                if exc.code != 401:
                    raise RuntimeError(f"/api/status without token -> {exc.code}") from None
            missing = {k: v for k, v in sorted(ctx.unavailable.items())}
        finally:
            shutdown(ctx)
    if missing:
        raise RuntimeError("components unavailable: " + "; ".join(f"{k} ({v})" for k, v in missing.items()))
    return "200 with token, 401 without; all components built"


def check_webview() -> str:
    import webview  # noqa: F401
    return "import ok"


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("imports", check_imports),
    ("no_torch", check_no_torch),
    ("wcvp", check_wcvp),
    ("manifests", check_manifests),
    ("images", check_images),
    ("dpapi", check_dpapi),
    ("server", check_server),
    ("webview", check_webview),
]


def run(json_out: str | None) -> int:
    """Run every check, print a summary, optionally write JSON; 0 when all pass."""
    results = []
    root = logging.getLogger()
    quiet = logging.NullHandler() if not root.handlers else None   # keep logging's last-resort output off the console
    if quiet:
        root.addHandler(quiet)
    try:
        _run_checks(results)
    finally:
        if quiet:
            root.removeHandler(quiet)
    passed = all(r["ok"] for r in results)
    summary = {"app_version": __version__, "python": sys.version.split()[0],
               "frozen": bool(getattr(sys, "frozen", False)), "passed": passed, "checks": results}
    if json_out:
        from .fsutil import write_json
        write_json(json_out, summary)
    print("自检通过" if passed else "自检未通过", flush=True)
    return 0 if passed else 1


def _run_checks(results: list) -> None:
    for name, fn in CHECKS:
        t0 = time.monotonic()
        try:
            detail, ok = fn(), True
        except Exception as exc:
            detail, ok = f"{type(exc).__name__}: {exc}", False
            log.debug("selftest %s failed\n%s", name, traceback.format_exc())
        results.append({"name": name, "ok": ok, "detail": detail, "seconds": round(time.monotonic() - t0, 2)})
        print(f"[{'通过' if ok else '失败'}] {name}: {detail}", flush=True)
