"""Background jobs (SPEC 7.3)."""
from __future__ import annotations

import bottle

from ..errors import NotFound
from .http import query_flag, send


def register(app: bottle.Bottle, ctx) -> None:
    @app.get("/api/jobs")
    def list_jobs():
        return send([j.to_dict() for j in ctx.jobs.list(active_only=query_flag("active"))])

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id):
        job = ctx.jobs.get(job_id)
        if job is None:
            raise NotFound("找不到该任务")
        return send(job.to_dict())

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel_job(job_id):
        if ctx.jobs.get(job_id) is None:
            raise NotFound("找不到该任务")
        ctx.jobs.cancel(job_id)
        return send({"ok": True})
