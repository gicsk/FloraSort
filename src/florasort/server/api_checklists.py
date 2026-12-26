"""Checklist endpoints (SPEC 7.6): import, CRUD, TaxonClean check, a checklist from iNaturalist
observations around a point (and that point read from a photo folder's GPS), GBIF prefetch."""
from __future__ import annotations

import logging
from urllib.parse import unquote

import bottle

from ..checklists import check_point, photo_center
from ..errors import BadInput, NoKey, PbiError
from .http import json_body, raw_body, send

log = logging.getLogger(__name__)

MAX_CHECKLIST_BYTES = 20 * 1024 * 1024


def _header_text(name: str) -> str:
    """A header value sent with encodeURIComponent (non-ASCII arrives percent-encoded)."""
    value = bottle.request.get_header(name, "") or ""
    try:
        value = value.encode("latin-1").decode("utf-8", "replace")
    except UnicodeEncodeError:
        pass
    return " ".join(unquote(value).split())


def _store(ctx):
    store = ctx.checklists
    if not store:
        raise PbiError("名录组件不可用", status=503)
    return store


def register(app: bottle.Bottle, ctx) -> None:
    @app.post("/api/checklists")
    def import_checklist():
        data, filename = raw_body(MAX_CHECKLIST_BYTES)
        if not data:
            raise BadInput("没有收到文件内容")
        if not filename:
            raise BadInput("缺少文件名（X-Filename 请求头）")
        name = _header_text("X-Name") or None
        return send(_store(ctx).import_bytes(data, filename, name))

    @app.get("/api/checklists")
    def list_checklists():
        return send(_store(ctx).list())

    @app.post("/api/checklists/inat")
    def from_inat():
        body = json_body()
        store = _store(ctx)
        inat = getattr(store.resolver, "inat", None) if store.resolver else None
        missing = [k for k in ("lat", "lng") if body.get(k) is None]
        if missing:
            raise BadInput("缺少纬度或经度")
        lat, lng, radius, min_count = check_point(body["lat"], body["lng"], body.get("radius_km", 20),
                                                  body.get("min_count", 1))
        name = body.get("name") or None
        if name is not None and not isinstance(name, str):
            raise BadInput("name 必须是文字")
        if not inat:
            raise PbiError("iNaturalist 组件不可用", status=503)

        def run(job):
            return store.import_inat(inat, lat, lng, radius, name=name, job=job, min_count=min_count)

        job = ctx.jobs.submit("checklist_inat", run, lane="net", title="从 iNaturalist 生成名录",
                              meta={"lat": lat, "lng": lng, "radius_km": radius})
        return send({"job_id": job.id}, 202)

    @app.post("/api/checklists/inat/center")
    def inat_center():
        folder = json_body().get("folder")
        if not isinstance(folder, str):
            raise BadInput("请选择照片文件夹")
        return send(photo_center(folder))

    @app.post("/api/checklists/<cid>/prefetch")
    def prefetch(cid):
        store = _store(ctx)
        store.get(cid)                       # 404 before anything else
        running = ctx.jobs.find_active("checklist_prefetch", checklist_id=cid)
        if running is not None:
            return send({"job_id": running.id, "missing": running.meta.get("missing", 0)}, 202)
        missing = store.gbif_missing(cid)
        if not missing:                      # all cached, or GBIF switched off
            return send({"job_id": None, "missing": 0})
        job = ctx.jobs.submit("checklist_prefetch", lambda job: store.prefetch(cid, job), lane="net",
                              title="预取 GBIF 异名关系", meta={"checklist_id": cid, "missing": missing})
        return send({"job_id": job.id, "missing": missing}, 202)

    @app.get("/api/checklists/<cid>")
    def get_checklist(cid):
        return send(_store(ctx).get(cid))

    @app.route("/api/checklists/<cid>", method="PATCH")
    def patch_checklist(cid):
        body = json_body()
        name = body.get("name")
        default = body.get("default")
        if name is not None and not isinstance(name, str):
            raise BadInput("name 必须是文字")
        if default is not None and not isinstance(default, bool):
            raise BadInput("default 必须是 true 或 false")
        return send(_store(ctx).update(cid, name=name, default=default))

    @app.delete("/api/checklists/<cid>")
    def delete_checklist(cid):
        _store(ctx).delete(cid)
        return send({})

    @app.post("/api/checklists/<cid>/taxonclean")
    def taxonclean(cid):
        store = _store(ctx)
        store.get(cid)                       # 404 before anything else
        running = ctx.jobs.find_active("checklist_taxonclean", checklist_id=cid)
        if running is not None:
            return send({"job_id": running.id}, 202)
        botai = ctx.botai
        if not botai:
            raise PbiError("BotAI 组件不可用", status=503)
        if not botai.configured():
            raise NoKey("还没有设置 BotAI key（在设置页填写后再校对）")
        job = ctx.jobs.submit("checklist_taxonclean", lambda job: store.taxonclean(cid, botai, job),
                              lane="net", title="TaxonClean 校对名录", meta={"checklist_id": cid})
        return send({"job_id": job.id}, 202)
