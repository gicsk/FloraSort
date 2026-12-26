"""Helpers for API route modules: JSON responses, request bodies, PbiError -> JSON (SPEC 5.1 / 7.1).

Every api_*.py should answer with `send(obj)` (lists included) and raise PbiError subclasses for
failures; the error plugin installed by create_app turns them into
{"error": {"code", "message", "detail"}} with HTTP status = error.status.
"""
from __future__ import annotations

import functools
import json
import logging
import os
from http import HTTPStatus
from urllib.parse import unquote

import bottle

from ..errors import BadInput, PbiError

log = logging.getLogger(__name__)

JSON_TYPE = "application/json; charset=utf-8"


def _status_line(status: int) -> str:
    try:
        return f"{status} {HTTPStatus(status).phrase}"
    except ValueError:
        return f"{status} {'Client Closed Request' if status == 499 else 'Error'}"


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_default)


def _default(o):
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if hasattr(o, "tolist"):   # numpy arrays / scalars
        return o.tolist()
    if isinstance(o, os.PathLike):
        return os.fspath(o)
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def send(obj, status=200):
    """JSON body (ensure_ascii=False) with Cache-Control: no-store. Return its result from the route."""
    bottle.response.status = _status_line(int(status))
    bottle.response.content_type = JSON_TYPE
    bottle.response.set_header("Cache-Control", "no-store")
    return dumps(obj)


def error_body(code: str, message: str, detail: str = "") -> dict:
    return {"error": {"code": code, "message": message, "detail": detail}}


def send_error(exc: PbiError):
    return send({"error": exc.to_dict()}, exc.status)


def _content_length() -> int:
    try:
        return int(bottle.request.environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        raise BadInput("Content-Length 无效") from None


def _read(max_bytes: int) -> bytes:
    n = _content_length()
    if n > max_bytes:
        raise PbiError(f"上传内容过大（上限 {max_bytes // 1_000_000} MB）", code="BAD_INPUT", status=413)
    if n <= 0:
        return b""
    data = bottle.request.body.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise PbiError(f"上传内容过大（上限 {max_bytes // 1_000_000} MB）", code="BAD_INPUT", status=413)
    return data


def json_body(max_bytes=2_000_000) -> dict:
    """Parsed JSON object from the request body; an empty body gives {}."""
    data = _read(max_bytes)
    if not data.strip():
        return {}
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise BadInput("请求体不是有效的 JSON") from None
    if not isinstance(obj, dict):
        raise BadInput("请求体必须是 JSON 对象")
    return obj


def raw_body(max_bytes: int) -> tuple[bytes, str]:
    """(bytes, filename) of a raw upload; filename comes from the X-Filename header
    (encodeURIComponent'ed by the page) reduced to a bare file name, "" when absent."""
    data = _read(max_bytes)
    name = bottle.request.get_header("X-Filename", "") or ""
    try:
        name = unquote(name.encode("latin-1").decode("utf-8", "replace"))
    except UnicodeEncodeError:
        name = unquote(name)
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().strip(".")
    name = "".join(ch for ch in name if ch >= " " and ch not in '<>:"|?*')[:200]
    return data, name


def error_plugin(callback):
    """Bottle plugin: PbiError -> JSON error with its status; other exceptions -> 500 INTERNAL."""

    @functools.wraps(callback)
    def wrapper(*args, **kwargs):
        try:
            return callback(*args, **kwargs)
        except bottle.HTTPResponse:
            raise
        except PbiError as exc:
            if exc.status >= 500:
                log.warning("%s %s -> %s %s (%s)", bottle.request.method, bottle.request.path,
                            exc.code, exc.message, exc.detail)
            return send_error(exc)
        except Exception as exc:
            log.exception("unhandled error in %s %s", bottle.request.method, bottle.request.path)
            return send(error_body("INTERNAL", "内部错误，详情见日志", f"{type(exc).__name__}: {exc}"), 500)

    return wrapper


def query_flag(name: str) -> bool:
    return (bottle.request.query.get(name) or "").lower() in ("1", "true", "yes", "on")
