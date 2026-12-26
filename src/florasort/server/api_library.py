"""Reference library endpoints (SPEC 7.7)."""
from __future__ import annotations

import logging
import os

import bottle

from ..errors import BadInput, PbiError
from .http import json_body, send

log = logging.getLogger(__name__)


def _library(ctx):
    lib = ctx.library
    if not lib:
        raise PbiError("参考图库组件不可用", status=503)
    return lib


def embedded_counts(ctx) -> dict[str, int]:
    """{model_id: library photos already embedded} for the installed models (and the active one)."""
    model_ids: list[str] = []
    try:
        if ctx.models:
            model_ids = list(ctx.models.installed())
    except Exception:
        log.exception("cannot list installed models")
    try:
        mid = ctx.engine.model_id if ctx.engine else None
        if mid and mid not in model_ids:
            model_ids.append(mid)
    except Exception:
        pass
    if not model_ids:
        return {}
    try:
        return ctx.library.embedded_counts(ctx.paths.cache, model_ids)
    except Exception:
        log.exception("cannot count library embeddings")
        return {}


def library_status(ctx) -> dict:
    lib = _library(ctx)
    return lib.status(embedded_counts(ctx))


def register(app: bottle.Bottle, ctx) -> None:
    @app.get("/api/library")
    def get_library():
        return send(library_status(ctx))

    @app.put("/api/library")
    def put_library():
        lib = _library(ctx)
        body = json_body()
        roots = body.get("roots")
        if not isinstance(roots, list):
            raise BadInput("roots 必须是文件夹列表")
        cur = lib.config()
        exclude = body.get("exclude") if "exclude" in body else cur.get("exclude")
        if "archive_root" in body:           # null = the first root, "" = none
            archive_root = body["archive_root"]
        else:                                # keep a chosen one; a defaulted one follows roots[0]
            archive_root = cur.get("archive_root")
            if cur.get("roots") and archive_root == cur["roots"][0] or archive_root and not os.path.isdir(archive_root):
                archive_root = None          # (a folder that is gone must not stop the pages, which do not show it)
        if archive_root is not None and not isinstance(archive_root, str):
            raise BadInput("archive_root 必须是路径或 null")
        lib.set_config(roots, exclude, archive_root)
        return send(library_status(ctx))

    @app.post("/api/library/scan")
    def scan():
        lib = _library(ctx)
        if not lib.config()["roots"]:
            raise BadInput("还没有设置参考图库的根目录")
        running = ctx.jobs.find_active("library_scan")
        if running is not None:
            return send({"job_id": running.id}, 202)
        job = ctx.jobs.submit("library_scan", lib.scan, lane="compute", title="扫描参考图库")
        return send({"job_id": job.id}, 202)

    @app.post("/api/library/embed")
    def embed():
        lib = _library(ctx)
        json_body()                          # {} (the active model is used)
        engine = ctx.engine
        if not engine:
            raise PbiError("本地 BioCLIP 不可用：还没有安装运行环境或模型", code="MODEL_NOT_INSTALLED", status=412)
        ok, reason = engine.available()
        if not ok:
            raise PbiError(reason or "本地 BioCLIP 不可用", code="MODEL_NOT_INSTALLED", status=412)
        if not lib.photos:
            raise BadInput("参考图库里还没有带学名的照片（先设置根目录并扫描）")
        running = ctx.jobs.find_active("library_embed")
        if running is not None:
            return send({"job_id": running.id}, 202)
        job = ctx.jobs.submit("library_embed", lambda job: lib.embed(engine, job), lane="compute",
                              title="计算参考图库特征", meta={"model_id": getattr(engine, "model_id", None)})
        return send({"job_id": job.id}, 202)
