"""Batch endpoints (SPEC 7.5): preview a folder, start / continue / retry a run, list, delete
(records only), export CSV tables or the whole record, import a record, follow a moved photo folder."""
from __future__ import annotations

import contextlib
import logging
import os

import bottle

from .. import export, transfer
from ..errors import BadInput, Conflict, NotFound
from ..paths import why_read_only
from ..pipeline import BatchOptions, clean_folder
from .http import json_body, send

EXPORT_KINDS = ("groups", "species", "batch")
log = logging.getLogger(__name__)


def register(app: bottle.Bottle, ctx) -> None:
    def active_jobs() -> dict[str, str]:
        """{batch_id: job id} of the batch runs that are queued or running."""
        return {j.meta.get("batch_id"): j.id for j in ctx.jobs.list(active_only=True) if j.kind == "batch"}

    def with_job(summary: dict, jobs: dict[str, str] | None = None) -> dict:
        jobs = active_jobs() if jobs is None else jobs
        return {**summary, "job_id": jobs.get(summary.get("batch_id")), "folder_missing": transfer.folder_missing(summary.get("folder") or "")}

    def stored_settings(batch_id: str | None) -> dict:
        if not batch_id:
            return {}
        try:
            settings = ctx.batches.summary(batch_id).get("settings")
        except NotFound:
            return {}
        return settings if isinstance(settings, dict) else {}

    @app.post("/api/batches/preview")
    def preview():
        body = json_body()
        return send(ctx.runner.preview(body.get("folder") or ""))

    def check_folder(folder: str, batch_id: str | None, body: dict) -> None:
        """Before the first run: photos of a folder that cannot be written to could be identified, but not moved."""
        if body.get("read_only_ok") or not os.path.isdir(folder):
            return
        if batch_id and ctx.batches.exists(batch_id) and ctx.batches.load_results(batch_id).get("groups"):
            return
        if why := why_read_only(folder):
            raise Conflict(f"这个文件夹不能写入（{why}）", code="FOLDER_READ_ONLY")

    @app.post("/api/batches")
    def create():
        body = json_body()
        folder = clean_folder(body.get("folder"))
        settings = stored_settings(ctx.batches.find_by_folder(folder))
        opts = BatchOptions.from_dict(body, settings=settings, config=ctx.config)
        if body.get("start") is False:           # only save it; POST /api/batches/<id>/run starts it
            return send({"batch_id": ctx.runner.create(folder, opts), "job_id": None})
        check_folder(folder, ctx.batches.find_by_folder(folder), body)
        batch_id, job = ctx.runner.start(folder, opts)
        return send({"batch_id": batch_id, "job_id": job.id}, 202)

    @app.get("/api/batches")
    def list_batches():
        jobs = active_jobs()
        return send([with_job(s, jobs) for s in ctx.batches.list()])

    @app.get("/api/batches/<batch_id>")
    def get_batch(batch_id):
        return send(with_job(ctx.batches.summary(batch_id)))

    @app.delete("/api/batches/<batch_id>")
    def delete_batch(batch_id):
        ctx.batches.summary(batch_id)            # NotFound for an unknown batch
        job = ctx.jobs.find_active("batch", batch_id=batch_id)
        if job is not None:
            raise Conflict("这个批次正在识别，请先取消任务", code="BATCH_BUSY", detail=job.id)
        ctx.batches.delete(batch_id)
        return send({})

    def idle(batch_id: str | None) -> None:
        job = ctx.jobs.find_active("batch", batch_id=batch_id) if batch_id else None
        if job is not None:
            raise Conflict("这个批次正在识别，请等它完成或先取消", code="BATCH_BUSY", detail=job.id)

    @contextlib.contextmanager
    def quiet(batch_id: str):
        """No run of this batch goes on, and none starts meanwhile."""
        with ctx.runner._lock:
            idle(batch_id)
            yield

    @app.post("/api/batches/import")
    def import_batch():
        """{"folder", "replace"}: the batch from the record file in this photo folder."""
        body = json_body()
        folder = clean_folder(body.get("folder"))
        idle(ctx.batches.find_by_folder(folder))
        return send(transfer.import_batch(ctx.batches, ctx.kv, folder, replace=bool(body.get("replace")),
                                          backup_dir=ctx.paths.exports, quiet=quiet))

    @app.post("/api/batches/<batch_id>/folder")
    def set_folder(batch_id):
        """{"folder"}: where the batch's photo folder is now."""
        ctx.batches.summary(batch_id)            # NotFound for an unknown batch
        return send(transfer.relocate(ctx.batches, batch_id, clean_folder(json_body().get("folder")), quiet=quiet))

    @app.post("/api/batches/<batch_id>/no-baidu")
    def no_baidu(batch_id):
        """Switch Baidu off for this batch; its groups do not wait for it any more."""
        ctx.batches.summary(batch_id)            # NotFound for an unknown batch
        ctx.runner.no_baidu(batch_id)
        return send(ctx.batches.summary(batch_id))

    @app.post("/api/batches/<batch_id>/run")
    def run_batch(batch_id):
        """Continue an unfinished batch, add new photos, refresh, or retry pending sources."""
        info = ctx.batches.summary(batch_id)
        body = json_body()
        folder = info.get("folder") or body.get("folder")
        if not folder:
            raise BadInput("这个批次没有记录照片文件夹")
        if body.get("folder") and info.get("folder") and \
                os.path.normcase(clean_folder(body["folder"])) != os.path.normcase(clean_folder(info["folder"])):
            raise BadInput("文件夹与这个批次不一致；要识别别的文件夹请新建批次")
        settings = info.get("settings") if isinstance(info.get("settings"), dict) else {}
        opts = BatchOptions.from_dict(body, settings=settings, config=ctx.config)
        check_folder(folder, batch_id, body)
        bid, job = ctx.runner.start(folder, opts)
        return send({"batch_id": bid, "job_id": job.id})

    @app.post("/api/batches/<batch_id>/export")
    def export_batch(batch_id):
        body = json_body()
        kind = body.get("kind") or "groups"
        if kind not in EXPORT_KINDS:
            raise BadInput("导出类型只能是 groups、species 或 batch")
        dest = body.get("dest_dir")
        results = ctx.batches.load_results(batch_id)
        decisions = ctx.batches.load_decisions(batch_id)
        fn = export.export_groups_csv if kind == "groups" else export.export_species_csv
        resolver = getattr(ctx, "names", None)

        def writer(res, dec, where):
            if kind == "batch":
                return transfer.export_batch(ctx.batches, ctx.kv, batch_id, where)
            return fn(res, dec, where, resolver=resolver)
        if dest:
            dest = str(dest).strip().strip('"')
            if not os.path.isabs(dest):
                raise BadInput("导出文件夹必须是完整路径")
            try:
                path = writer(results, decisions, dest)
            except OSError as exc:
                raise BadInput(f"无法写入导出文件：{exc.strerror or exc}", detail=str(exc)) from None
            return send({"path": str(path), "fallback": False})
        # default: the batch's photo folder (where the photos are); the data folder's exports
        # only when that folder is gone or cannot be written
        folder = results.get("folder") or ""
        if folder and os.path.isdir(folder):
            try:
                return send({"path": str(writer(results, decisions, folder)), "fallback": False})
            except OSError as exc:
                log.warning("export into %s failed (%s); using the exports folder", folder, exc)
        try:
            path = writer(results, decisions, str(ctx.paths.exports))
        except OSError as exc:
            raise BadInput(f"无法写入导出文件：{exc.strerror or exc}", detail=str(exc)) from None
        return send({"path": str(path), "fallback": True})
