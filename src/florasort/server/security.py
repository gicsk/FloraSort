"""Request guard for the local server (SPEC 7.1), applied at the WSGI layer before Bottle routing.

Order of checks: Host header == 127.0.0.1:<port> (403) -> GET /auth?t=<token> sets the session
cookie -> session cookie `pbi_s` or `X-PBI-Token` header (401) -> no dot segments, backslashes,
colons or NULs in the path (404) -> state-changing methods need `X-PBI: 1` (or the token header)
and a matching Origin when one is sent (403). Every response gets no-store / nosniff, HTML gets
the CSP, and no CORS header ever leaves the server.
"""
from __future__ import annotations

import hmac
import json
import logging
from pathlib import Path
from urllib.parse import parse_qs

log = logging.getLogger(__name__)

COOKIE = "pbi_s"
CSP = ("default-src 'self'; img-src 'self' data: https://*.plantnet.org; script-src 'self' 'unsafe-inline'; "
       "style-src 'self' 'unsafe-inline'; connect-src 'self'")
UNSAFE_METHODS = ("POST", "PUT", "PATCH", "DELETE")
_SAFE_METHODS = ("GET", "HEAD")

_PAGE_401 = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>FloraSort</title>
<style>body{font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;margin:15vh auto;max-width:560px;padding:0 16px;color:#1d2320}
@media (prefers-color-scheme: dark){body{background:#141816;color:#e5ebe7}}</style></head>
<body><h2>请从 FloraSort 程序打开</h2><p>这个页面只能由 FloraSort 程序打开。请关闭此页，
再从开始菜单或 FloraSort.exe 启动；如果程序已经在运行，双击 FloraSort.exe 会把窗口提到前台。</p></body></html>"""


def _json(code: str, message: str) -> bytes:
    return json.dumps({"error": {"code": code, "message": message, "detail": ""}},
                      ensure_ascii=False).encode("utf-8")


class Guard:
    def __init__(self, token: str, port: int):
        self.token = token
        self.port = int(port)
        self.host = f"127.0.0.1:{self.port}"
        self.origin = f"http://{self.host}"

    # -- WSGI wrapper ------------------------------------------------------------------------------
    def wrap(self, environ, start_response, app):
        """Run `app` (the Bottle wsgi callable) behind the checks."""
        denied = self.check(environ)
        if denied is not None:
            status, headers, body = denied
            start_response(status, self.secure_headers(headers))
            return [] if environ.get("REQUEST_METHOD") == "HEAD" else [body]

        def sr(status, headers, exc_info=None):
            return start_response(status, self.secure_headers(headers), exc_info)

        return app(environ, sr)

    def check(self, environ) -> tuple[str, list, bytes] | None:
        """None when the request may proceed, else (status, headers, body)."""
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "") or "/"
        api = path.startswith("/api/")

        if environ.get("HTTP_HOST", "") != self.host:
            log.warning("rejected request with Host %r", environ.get("HTTP_HOST"))
            return self._deny("403 Forbidden", api, "FORBIDDEN", "Host 不正确", html="Forbidden")

        if path == "/auth":
            return self._auth(environ, method)

        if not self.authorized(environ):
            if api:
                return ("401 Unauthorized", [("Content-Type", "application/json; charset=utf-8")],
                        _json("UNAUTHORIZED", "未授权：请从 FloraSort 程序打开"))
            return ("401 Unauthorized", [("Content-Type", "text/html; charset=utf-8")], _PAGE_401.encode("utf-8"))

        if not path_is_clean(path):
            return self._deny("404 Not Found", api, "NOT_FOUND", "找不到该资源", html="Not Found")

        if method in UNSAFE_METHODS:
            if environ.get("HTTP_X_PBI") != "1" and not self._token_header_ok(environ):
                return self._deny("403 Forbidden", api, "FORBIDDEN", "请求缺少 X-PBI 头", html="Forbidden")
            origin = environ.get("HTTP_ORIGIN")
            if origin is not None and origin != self.origin:
                log.warning("rejected %s %s from Origin %r", method, path, origin)
                return self._deny("403 Forbidden", api, "FORBIDDEN", "来源不被允许", html="Forbidden")
        elif method not in _SAFE_METHODS:
            return self._deny("405 Method Not Allowed", api, "BAD_INPUT", "不支持的请求方法", html="Method Not Allowed")
        return None

    def authorized(self, environ) -> bool:
        if self._token_header_ok(environ):
            return True
        for value in _cookie_values(environ.get("HTTP_COOKIE", ""), COOKIE):
            if hmac.compare_digest(value.encode("utf-8", "replace"), self.token.encode("ascii")):
                return True
        return False

    def secure_headers(self, headers: list) -> list:
        out = [(k, v) for k, v in headers
               if not k.lower().startswith("access-control-") and k.lower() != "cache-control"]
        out.append(("Cache-Control", "no-store"))
        names = {k.lower() for k, _ in out}
        if "x-content-type-options" not in names:
            out.append(("X-Content-Type-Options", "nosniff"))
        if "x-frame-options" not in names:
            out.append(("X-Frame-Options", "DENY"))
        if "referrer-policy" not in names:
            out.append(("Referrer-Policy", "no-referrer"))
        ctype = next((v for k, v in out if k.lower() == "content-type"), "")
        if ctype.lower().startswith("text/html") and "content-security-policy" not in names:
            out.append(("Content-Security-Policy", CSP))
        return out

    # -- internals ---------------------------------------------------------------------------------
    def _token_header_ok(self, environ) -> bool:
        value = environ.get("HTTP_X_PBI_TOKEN")
        return bool(value) and hmac.compare_digest(value.encode("utf-8", "replace"), self.token.encode("ascii"))

    def _auth(self, environ, method: str):
        if method not in _SAFE_METHODS:
            return self._deny("405 Method Not Allowed", False, "BAD_INPUT", "", html="Method Not Allowed")
        qs = parse_qs(environ.get("QUERY_STRING", ""), keep_blank_values=True)
        t = (qs.get("t") or [""])[0]
        if not t or not hmac.compare_digest(t.encode("utf-8", "replace"), self.token.encode("ascii")):
            log.warning("rejected /auth with a wrong token")
            return ("401 Unauthorized", [("Content-Type", "text/html; charset=utf-8")], _PAGE_401.encode("utf-8"))
        nxt = safe_next((qs.get("next") or ["/"])[0])
        cookie = f"{COOKIE}={self.token}; HttpOnly; SameSite=Strict; Path=/"
        return ("303 See Other", [("Location", nxt), ("Set-Cookie", cookie),
                                  ("Content-Type", "text/plain; charset=utf-8")], b"")

    @staticmethod
    def _deny(status: str, api: bool, code: str, message: str, html: str):
        if api:
            return status, [("Content-Type", "application/json; charset=utf-8")], _json(code, message)
        return status, [("Content-Type", "text/plain; charset=utf-8")], html.encode("utf-8")


def _cookie_values(header: str, name: str) -> list[str]:
    out = []
    for part in header.split(";"):
        k, sep, v = part.strip().partition("=")
        if sep and k.strip() == name:
            out.append(v.strip().strip('"'))
    return out


def path_is_clean(path: str) -> bool:
    """No '.'/'..' segments, backslashes, colons or NUL anywhere in the (decoded) path."""
    if any(ch in path for ch in ("\\", "\x00", ":")):
        return False
    return not any(seg in (".", "..") for seg in path.split("/"))


def safe_next(nxt: str) -> str:
    """Only same-origin absolute paths are allowed as redirect targets."""
    if (not nxt.startswith("/") or nxt.startswith("//") or "\\" in nxt
            or any(c in nxt for c in "\r\n\x00") or not path_is_clean(nxt.split("?", 1)[0])):
        return "/"
    return nxt


def safe_join(base: Path, rel: str) -> Path | None:
    """`base/rel` if it stays inside `base` (after resolving), else None."""
    rel = rel.replace("\\", "/").lstrip("/")
    if not rel or not path_is_clean("/" + rel):
        return None
    base = Path(base).resolve()
    target = (base / rel).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return target


def is_within(path: str | Path, roots) -> bool:
    """True when `path` resolves to one of `roots` or somewhere below them (case-insensitive on Windows)."""
    import os
    try:
        p = os.path.normcase(os.path.realpath(str(path)))
    except (OSError, ValueError):
        return False
    for root in roots:
        if not root:
            continue
        try:
            r = os.path.normcase(os.path.realpath(str(root)))
            if os.path.commonpath([p, r]) == r:
                return True
        except (OSError, ValueError):
            continue
    return False
