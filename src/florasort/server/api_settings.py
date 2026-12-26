"""Settings and API keys (SPEC 7.2)."""
from __future__ import annotations

import logging

import bottle

from ..errors import BadInput, NoKey, NotFound, PbiError
from ..llm_vendors import KEY_NAMES
from ..secrets import KNOWN
from ..sources import baidu
from .http import json_body, send

log = logging.getLogger(__name__)

# Which client tests which key.
_TESTERS = {"plantnet_api_key": "plantnet", "botai_api_key": "botai", baidu.API_KEY: "baidu", **{k: "llm" for k in KEY_NAMES}}


def _check_name(name: str) -> None:
    if name not in KNOWN:
        raise NotFound(f"未知的密钥：{name}")


def register(app: bottle.Bottle, ctx) -> None:
    @app.get("/api/settings")
    def get_settings():
        return send(ctx.config.data())

    @app.route("/api/settings", method="PATCH")
    def patch_settings():
        body = json_body()
        bio = body.get("bioclip") if isinstance(body, dict) else None
        if isinstance(bio, dict) and "python_exe" in bio:
            exe = bio["python_exe"]
            if exe not in (None, "") and exe != ctx.config.get("bioclip.python_exe"):
                # only /api/runtime/use-python may switch the worker Python: it checks the interpreter first
                raise BadInput("要换用别的 Python，请在“本地模型”页选择“使用已有的 Python”")
        data = ctx.config.update(body)
        if isinstance(bio, dict) and "idle_unload_min" in bio and ctx.engine:
            ctx.engine.apply_idle()
        return send(data)

    @app.get("/api/secrets")
    def get_secrets():
        return send(ctx.secrets.status())

    @app.put("/api/secrets/<name>")
    def put_secret(name):
        _check_name(name)
        body = json_body(max_bytes=20_000)
        ctx.secrets.set(name, str(body.get("value") or ""))
        log.info("secret %s updated", name)
        if name == "plantnet_api_key":
            ctx.quota.plantnet_forget()
        return send(ctx.secrets.status()[name])

    @app.delete("/api/secrets/<name>")
    def delete_secret(name):
        _check_name(name)
        ctx.secrets.delete(name)
        log.info("secret %s deleted", name)
        return send(ctx.secrets.status()[name])

    @app.post("/api/secrets/<name>/test")
    def test_secret(name):
        """{"value": null} tests the saved key; Baidu's two are tested together: {"value": API Key,
        "secret": Secret Key}, null = the saved one. A rejected key is not an HTTP error: the answer is
        {"ok": false, "code", "message"} so the page can show it next to the field."""
        _check_name(name)
        if name not in _TESTERS:
            raise BadInput("Secret Key 要和 API Key 一起测试")
        body = json_body(max_bytes=20_000)
        value, secret = (str(v).strip() if v else None for v in (body.get("value"), body.get("secret")))
        if value is None and not ctx.secrets.get(name):
            return send({"ok": False, "code": "NO_KEY", "message": "还没有保存这个 key"})
        client = getattr(ctx, _TESTERS[name])
        try:
            result = (client.test_key(value, name) if name in KEY_NAMES else client.test_key(value, secret) if name == baidu.API_KEY
                      else client.test_key(value)) or {}
        except NoKey as exc:
            return send({"ok": False, "code": exc.code, "message": exc.message})
        except PbiError as exc:
            if exc.status == 503:   # component missing: a real server-side problem
                raise
            return send({"ok": False, "code": exc.code, "message": exc.message, "detail": exc.detail})
        out = dict(result)
        out.setdefault("ok", True)
        out.setdefault("message", "Key 有效" if out["ok"] else "Key 无效")
        return send(out)
