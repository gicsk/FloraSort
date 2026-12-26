"""Bottle application factory (SPEC 5.1 / 7.1).

create_app wires: the security Guard (WSGI layer), the PbiError -> JSON plugin, every
`server/api_*.py` module through its `register(app, ctx)` function, and static UI files.
A missing or failing API module is logged and skipped so the rest of the server still starts.
"""
from __future__ import annotations

import importlib
import logging
import re

import bottle

from ..paths import ui_dir
from .http import dumps, error_body, error_plugin
from .security import Guard, safe_join

log = logging.getLogger(__name__)

# Registration order; owners: A system/settings/jobs, B checklists/library, C batches/review/layers, D models.
API_MODULES = ("api_system", "api_settings", "api_jobs", "api_checklists", "api_library",
               "api_batches", "api_review", "api_layers", "api_models")

MAX_UPLOAD = 300 * 1024 * 1024
_PAGE_RE = re.compile(r"^[a-z0-9_-]{1,40}$")

_MISSING_UI = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>FloraSort</title></head>
<body style="font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;margin:15vh auto;max-width:560px;padding:0 16px">
<h2>FloraSort</h2><p>界面文件缺失（ui/{page}）。服务本身在运行，可以访问 <a href="/api/status">/api/status</a>。</p></body></html>"""


class PbiBottle(bottle.Bottle):
    """Bottle app whose WSGI entry runs the security guard first."""

    guard: Guard | None = None

    def wsgi(self, environ, start_response):
        if self.guard is None:
            return super().wsgi(environ, start_response)
        return self.guard.wrap(environ, start_response, super().wsgi)


def create_app(ctx, token: str, port: int) -> bottle.Bottle:
    bottle.BaseRequest.MEMFILE_MAX = 32 * 1024 * 1024   # larger bodies spill to a temp file
    app = PbiBottle(catchall=True)
    app.guard = Guard(token, port)
    app.uninstall(bottle.JSONPlugin)                  # replace with a non-ASCII-escaping one
    app.install(bottle.JSONPlugin(json_dumps=dumps))
    app.install(error_plugin)
    app.config["pbi.ctx"] = ctx
    app.config["pbi.port"] = port
    app.default_error_handler = _error_page

    loaded, failed = [], {}
    for name in API_MODULES:
        try:
            mod = importlib.import_module(f"florasort.server.{name}")
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.endswith(name):
                log.info("API module %s not present, skipped", name)
            else:
                log.exception("API module %s failed to import", name)
            failed[name] = f"{type(exc).__name__}: {exc}"
            continue
        except Exception as exc:
            log.exception("API module %s failed to import", name)
            failed[name] = f"{type(exc).__name__}: {exc}"
            continue
        try:
            mod.register(app, ctx)
            loaded.append(name)
        except Exception as exc:
            log.exception("API module %s failed to register", name)
            failed[name] = f"{type(exc).__name__}: {exc}"
    app.config["pbi.api_modules"] = loaded
    app.config["pbi.api_failed"] = failed
    _static_routes(app)
    return app


def _static_routes(app: bottle.Bottle) -> None:
    @app.get("/")
    def index():
        return _page("index")

    @app.get("/<page>.html")
    def page(page):
        if not _PAGE_RE.match(page):
            bottle.abort(404)
        return _page(page)

    @app.get("/static/<path:path>")
    def static(path):
        target = safe_join(ui_dir(), path)
        if target is None or not target.is_file():
            bottle.abort(404)
        return bottle.static_file(target.name, root=str(target.parent))


def _page(name: str):
    target = ui_dir() / f"{name}.html"
    if target.is_file():
        return bottle.static_file(target.name, root=str(target.parent), mimetype="text/html", charset="utf-8")
    if name == "index":
        bottle.response.content_type = "text/html; charset=utf-8"
        return _MISSING_UI.format(page=f"{name}.html")
    bottle.abort(404)


def _error_page(err: bottle.HTTPError):
    """JSON errors under /api/, short plain text elsewhere (Bottle's default page leaks details)."""
    status = err.status_code
    msg = {404: "找不到该资源", 405: "不支持的请求方法", 413: "上传内容过大"}.get(status, "内部错误")
    if bottle.request.path.startswith("/api/"):
        bottle.response.content_type = "application/json; charset=utf-8"
        code = {404: "NOT_FOUND", 405: "BAD_INPUT", 413: "BAD_INPUT"}.get(status, "INTERNAL")
        return dumps(error_body(code, msg))
    bottle.response.content_type = "text/plain; charset=utf-8"
    return f"{status} {msg}"
