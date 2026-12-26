"""Learning layer endpoints (SPEC 7.8): list, build from the reference library, import / export
.pbilayer.npz files, delete."""
from __future__ import annotations

import os

import bottle

from ..errors import BadInput, Conflict, PbiError
from ..fusion import LEARN_WEIGHT
from ..pipeline import build_layer, engine_state
from .http import json_body, raw_body, send

MAX_LAYER_BYTES = 300 * 1024 * 1024


def _number(body: dict, key: str, default: float, lo: float, hi: float, label: str) -> float:
    value = body.get(key, default)
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise BadInput(f"{label}必须是数字") from None
    if not lo <= value <= hi:
        raise BadInput(f"{label}应在 {lo:g}–{hi:g} 之间")
    return value


def register(app: bottle.Bottle, ctx) -> None:
    def active_model() -> str | None:
        try:
            return ctx.models.active() if ctx.models else None
        except Exception:
            return None

    @app.get("/api/layers")
    def list_layers():
        return send(ctx.layers.list(active_model()))

    @app.post("/api/layers/build")
    def build():
        body = json_body()
        name = str(body.get("name") or "").strip()[:100]
        if not name:
            raise BadInput("请给学习层起个名字")
        alpha = _number(body, "alpha", 1.0, 0.0, 100.0, "alpha ")
        threshold = _number(body, "threshold", 0.98, 0.01, 1.0, "阈值")
        weight = _number(body, "weight", LEARN_WEIGHT, 0.0, 100.0, "权重")
        engine, reason = engine_state(ctx)
        if engine is None:
            raise PbiError(reason or "本地 BioCLIP 模型不可用", code="MODEL_NOT_INSTALLED")
        running = ctx.jobs.find_active("layer_build")
        if running is not None:
            raise Conflict("已经有一个学习层在生成中", detail=running.id)

        def run(job):
            return build_layer(ctx, engine, name, job, alpha=alpha, threshold=threshold, weight=weight)

        job = ctx.jobs.submit("layer_build", run, lane="compute", title=f"生成学习层 {name}",
                              meta={"name": name})
        return send({"job_id": job.id})

    @app.post("/api/layers/import")
    def import_layer():
        data, filename = raw_body(MAX_LAYER_BYTES)
        if not data:
            raise BadInput("上传的文件是空的")
        return send(ctx.layers.import_bytes(data, filename or "layer.pbilayer.npz", active_model=active_model()))

    @app.post("/api/layers/<layer_id>/export")
    def export_layer(layer_id):
        body = json_body()
        dest = body.get("dest_dir")
        if dest:
            dest = str(dest).strip().strip('"')
            if not os.path.isabs(dest):
                raise BadInput("导出文件夹必须是完整路径")
        else:
            dest = str(ctx.paths.exports)
        try:
            path = ctx.layers.export_to(layer_id, dest)
        except OSError as exc:
            raise BadInput(f"无法写入导出文件：{exc.strerror or exc}", detail=str(exc)) from None
        return send({"path": path})

    @app.delete("/api/layers/<layer_id>")
    def delete_layer(layer_id):
        ctx.layers.delete(layer_id)
        return send({})
