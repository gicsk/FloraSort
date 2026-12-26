"""Local model and worker-runtime endpoints (SPEC 7.9).

    GET    /api/models                     registry + install state + hardware + runtime
    POST   /api/models/{id}/install        {"keep_raw": false, "reinstall": false} -> {"job_id"} (download lane)
    POST   /api/models/{id}/activate       -> {}
    DELETE /api/models/{id}                -> {}
    POST   /api/models/scan-local          {"folder"} -> {"job_id"}: find model files already on disk
    GET    /api/runtime                    runtime status
    GET    /api/runtime/candidates         Pythons on this computer with torch + open_clip
    POST   /api/runtime/install            {"variant": "auto|cu128|cpu"} -> {"job_id"} (download lane)
    POST   /api/runtime/use-python         {"python_exe": "C:\\...\\python.exe" | null} -> runtime status
    POST   /api/runtime/test               -> {"job_id"} (compute lane)
    DELETE /api/runtime                    -> {} (managed venv only)
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import bottle

from ..errors import BadInput, Conflict, PbiError
from .http import json_body, query_flag, send

log = logging.getLogger(__name__)

RUNTIME_VARIANTS = ("auto", "cu128", "cpu")


# ------------------------------------------------------------------------------------- helpers
def _need(component, what: str):
    if not component:
        raise PbiError(f"{what}组件暂不可用", status=503)
    return component


def _free_mb(path) -> int | None:
    p = Path(path)
    for cand in (p, *p.parents):
        if cand.is_dir():
            try:
                return int(shutil.disk_usage(cand).free // 2**20)
            except OSError:
                return None
    return None


def hardware_info(ctx, refresh: bool = False) -> dict:
    """hardware.detect() (cached by api_system when available) with disk space measured where
    models and the runtime go, plus recommend() computed against the model registry."""
    from ..bioclip import hardware
    try:
        from .api_system import hardware_dict
    except ImportError:
        hardware_dict = None
    hw = dict(hardware_dict(refresh=refresh)) if hardware_dict else hardware.detect(ctx.paths.models)
    hw.pop("recommend", None)
    models_free = _free_mb(ctx.paths.models)
    if models_free is not None:
        hw["disk_free_mb"] = models_free
        hw["disk_path"] = str(ctx.paths.models)
    hw["disk"] = {"models_dir": str(ctx.paths.models), "models_free_mb": models_free,
                  "runtime_dir": str(ctx.paths.runtime), "runtime_free_mb": _free_mb(ctx.paths.runtime)}
    try:
        registry = ctx.models.registry() if ctx.models else None
    except Exception:  # noqa: BLE001 - recommendation works without the registry
        registry = None
    hw["recommend"] = hardware.recommend(hw, registry)
    return hw


def runtime_status(ctx) -> dict:
    rt = _need(ctx.runtime, "BioCLIP 运行环境")
    st = dict(rt.status())
    job = ctx.jobs.find_active("runtime_install")
    st["job_id"] = job.id if job is not None else None
    if job is not None:
        st["state"] = "installing"
    return st


def models_payload(ctx, refresh_hw: bool = False) -> dict:
    models = _need(ctx.models, "模型管理")
    hw = hardware_info(ctx, refresh_hw)
    rec = hw.get("recommend") or {}
    fit = rec.get("models") or {}
    items = []
    for m in models.list():
        job = ctx.jobs.find_active("model_install", model_id=m["id"])
        m["job_id"] = job.id if job is not None else None
        if job is not None:
            m["state"] = "installing"
        m["fit"] = fit.get(m["id"])
        items.append(m)
    worker = {}
    if ctx.engine:
        try:
            worker = ctx.engine.status()
        except Exception:  # noqa: BLE001
            log.exception("engine status failed")
    try:
        runtime = runtime_status(ctx)
    except PbiError:
        runtime = {"state": "error", "error": "运行环境组件暂不可用"}
    return {"active": models.active(), "recommended": rec.get("model_id"), "hardware": hw,
            "runtime": runtime, "worker": worker, "models": items}


def _compute_busy(ctx) -> bool:
    return any(j.lane == "compute" for j in ctx.jobs.list(active_only=True))


def _engine_python(ctx) -> str | None:
    """Python of the running worker, or None when no worker runs."""
    if not ctx.engine:
        return None
    try:
        st = ctx.engine.status()
    except Exception:  # noqa: BLE001
        return None
    return st.get("python") if st.get("worker") not in (None, "stopped", "error") else None


def _same_file(a, b) -> bool:
    try:
        return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))
    except (TypeError, ValueError):
        return False


def _release_managed_venv(ctx, action: str) -> None:
    """Stop the worker when it runs from the managed venv (Windows locks its DLLs)."""
    py = _engine_python(ctx)
    if not py or not _same_file(py, ctx.runtime.venv_python):
        return
    if ctx.engine.busy or _compute_busy(ctx):
        raise Conflict(f"BioCLIP 正在使用托管运行环境，请等当前任务结束（或取消）后再{action}")
    ctx.engine.unload()


def _release_model(ctx, model_id: str) -> None:
    """Stop the worker when it has `model_id` loaded; refuse while a task uses it."""
    eng = ctx.engine
    if not eng:
        return
    try:
        st = eng.status()
    except Exception:  # noqa: BLE001
        return
    in_use = st.get("model_id") == model_id or getattr(eng, "model_id", None) == model_id
    if not in_use:
        return
    if eng.busy or _compute_busy(ctx):
        raise Conflict("有任务正在使用这个模型，请等任务结束（或取消）后再删除")
    if st.get("worker") not in ("stopped", None):
        eng.unload()


# ------------------------------------------------------------------------------------- routes
def register(app: bottle.Bottle, ctx) -> None:
    @app.get("/api/models")
    def list_models():
        return send(models_payload(ctx, refresh_hw=query_flag("refresh")))

    @app.post("/api/models/<model_id>/install")
    def install_model(model_id):
        models = _need(ctx.models, "模型管理")
        body = json_body()
        entry = models.entry(model_id)                       # NotFound for unknown ids
        running = ctx.jobs.find_active("model_install", model_id=model_id)
        if running is not None:
            return send({"job_id": running.id}, 202)
        if not entry.get("repo") or not entry.get("revision"):
            raise BadInput(f"模型 {model_id} 不能从网上安装（注册表里没有下载信息）")
        if models.is_installed(model_id) and not body.get("reinstall"):
            raise Conflict(f"模型 {entry.get('title') or model_id} 已经安装")
        keep_raw = bool(body.get("keep_raw", False))
        title = entry.get("short_title") or entry.get("title") or model_id
        job = ctx.jobs.submit("model_install", lambda job: models.install(model_id, job, keep_raw=keep_raw),
                              lane="download", title=f"安装模型 {title}", meta={"model_id": model_id})
        return send({"job_id": job.id}, 202)

    @app.post("/api/models/<model_id>/activate")
    def activate_model(model_id):
        models = _need(ctx.models, "模型管理")
        models.entry(model_id)
        json_body()
        models.activate(model_id)          # the engine switches on its next ensure_loaded()
        return send({})

    @app.delete("/api/models/<model_id>")
    def delete_model(model_id):
        models = _need(ctx.models, "模型管理")
        models.model_dir(model_id)          # validates the id (NotFound)
        if ctx.jobs.find_active("model_install", model_id=model_id) is not None:
            raise Conflict("这个模型正在下载安装，请先取消安装任务")
        _release_model(ctx, model_id)
        models.remove(model_id)
        return send({})

    @app.post("/api/models/scan-local")
    def scan_local_models():
        """Search a folder for model files / packs already on this computer (no download)."""
        models = _need(ctx.models, "模型管理")
        body = json_body()
        folder = str(body.get("folder") or "").strip().strip('"')
        if not folder or not os.path.isabs(folder) or not os.path.isdir(folder):
            raise BadInput(f"文件夹不存在：{folder}")
        running = ctx.jobs.find_active("model_scan_local")
        if running is not None:
            return send({"job_id": running.id}, 202)
        job = ctx.jobs.submit("model_scan_local", lambda job: models.scan_local(folder, job), lane="download",
                              title="在文件夹中查找 BioCLIP 模型文件", meta={"folder": folder})
        return send({"job_id": job.id}, 202)

    @app.get("/api/runtime/candidates")
    def runtime_candidates():
        """Pythons on this computer that already have torch and open_clip (a hint; use-python validates)."""
        rt = _need(ctx.runtime, "BioCLIP 运行环境")
        return send(rt.candidates(refresh=query_flag("refresh")))

    @app.get("/api/runtime")
    def get_runtime():
        return send(runtime_status(ctx))

    @app.post("/api/runtime/install")
    def install_runtime():
        rt = _need(ctx.runtime, "BioCLIP 运行环境")
        body = json_body()
        variant = str(body.get("variant") or "auto").strip().lower()
        if variant not in RUNTIME_VARIANTS:
            raise BadInput("variant 只能是 auto、cu128 或 cpu")
        running = ctx.jobs.find_active("runtime_install")
        if running is not None:
            return send({"job_id": running.id}, 202)
        if variant == "auto":
            variant = (hardware_info(ctx).get("recommend") or {}).get("runtime_variant") or "cpu"
        _release_managed_venv(ctx, "重新安装")
        label = "GPU 版 cu128" if variant == "cu128" else "CPU 版"
        job = ctx.jobs.submit("runtime_install", lambda job: rt.install(variant, job), lane="download",
                              title=f"安装 BioCLIP 运行环境（{label}）", meta={"variant": variant})
        return send({"job_id": job.id}, 202)

    @app.post("/api/runtime/use-python")
    def use_python():
        rt = _need(ctx.runtime, "BioCLIP 运行环境")
        body = json_body()
        exe = body.get("python_exe")
        if exe is None or (isinstance(exe, str) and not exe.strip()):
            ctx.config.update({"bioclip": {"python_exe": None}})     # stop using an existing Python
            return send(runtime_status(ctx))
        if not isinstance(exe, str):
            raise BadInput("python_exe 必须是 python.exe 的路径")
        rt.use_python(exe)                  # BadInput (400) with the reason when it fails
        return send(runtime_status(ctx))

    @app.post("/api/runtime/test")
    def test_runtime():
        eng = _need(ctx.engine, "BioCLIP")
        json_body()
        running = ctx.jobs.find_active("runtime_test")
        if running is not None:
            return send({"job_id": running.id}, 202)
        exe, _src = ctx.runtime.python_exe()
        if exe is None:
            raise PbiError("还没有安装 BioCLIP 运行环境（安装托管运行环境，或指定已有的 Python）",
                           code="WORKER_NOT_INSTALLED")
        job = ctx.jobs.submit("runtime_test", eng.runtime_test, lane="compute", title="测试 BioCLIP 运行环境")
        return send({"job_id": job.id}, 202)

    @app.delete("/api/runtime")
    def delete_runtime():
        rt = _need(ctx.runtime, "BioCLIP 运行环境")
        if ctx.jobs.find_active("runtime_install") is not None:
            raise Conflict("运行环境正在安装，请先取消安装任务")
        _release_managed_venv(ctx, "卸载")
        rt.uninstall()
        return send({})
