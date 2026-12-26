"""Review page routes (SPEC 7.10). Paths and request / response bodies are identical to the old
plant-id review_server, so the old review.html keeps working under /b/<batch_id>/:

    GET  /b/<id>                 301 -> /b/<id>/
    GET  /b/<id>/                ui/review.html (also /b/<id>/review.html)
    GET  /b/<id>/results.json    GET /b/<id>/decisions.json (404 when there is none yet)
    GET  /b/<id>/photo?g=&i=     the photo, wherever it is now (mover.current_path), as JPEG
    GET  /b/<id>/thumbs/<name>   name must be <16 hex>.jpg
    POST /b/<id>/save | apply | undo | delete   always HTTP 200: {"ok": true, ...} or {"ok": false, "error": "中文"}
    POST /b/<id>/target {gid, decision}  the name of the folder the group would be moved into
    POST /b/<id>/aside {gid, path}   take a photo out of its group ("移出")
    POST /b/<id>/assign {gid, paths} put photos that are set aside into a group ("take": true: also from other groups)
    GET / POST /b/<id>/position  the group and filter the user last looked at (review_pos.json; kept
                                 on the server because the port, and with it localStorage, changes)

Unknown batches, bad thumbnail names and out-of-range photo indexes answer 404.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from pathlib import Path
from urllib.parse import quote

import bottle

from .. import mover, transfer
from ..batches import batch_lock, read_decisions
from ..errors import PbiError
from ..fsutil import now_iso, read_json, write_json
from ..imaging import load_image
from ..mover import MoveRefused
from ..names.zh import tidy_results
from ..paths import long_path, ui_dir
from .http import dumps

log = logging.getLogger(__name__)

THUMB_RE = re.compile(r"^[0-9a-f]{16}\.jpg$")
PHOTO_SIDE = 2400
FULL_SIDE = 12000                         # asked for when the photo is zoomed in
POSITION_FILE = "review_pos.json"
RECORD_HEADER = "X-PBI-Record"           # which record the page shows (an import can replace it)
MAX_SAVE_BYTES = 20_000_000

_MISSING_PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>审核</title></head>
<body style="font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;margin:15vh auto;max-width:560px;padding:0 16px">
<h2>审核页文件缺失</h2><p>找不到 ui/review.html。批次数据仍可通过 <a href="results.json">results.json</a> 查看。</p>
<p><a href="/">← 批次列表</a></p></body></html>"""


def _not_found():
    bottle.abort(404, "找不到该资源")


def _bytes(data: bytes, ctype: str):
    bottle.response.content_type = ctype
    bottle.response.set_header("Cache-Control", "no-store")
    return data


def _read_file(path: Path) -> bytes:
    """A batch file; 404 only when there is none. While it is being replaced (Windows refuses the
    read for a moment) try again, then answer 503: the page must not take that for "no decisions"."""
    for delay in (0.05, 0.1, 0.2, 0.4, None):
        try:
            return path.read_bytes()
        except FileNotFoundError:
            _not_found()
        except OSError as exc:
            if delay is None:
                log.warning("cannot read %s: %s", path, exc)
                bottle.abort(503, "文件暂时读不出来，请重新加载")
            time.sleep(delay)


def _json_reply(obj: dict):
    """Old review_server contract: HTTP 200 with a JSON body, even for errors."""
    bottle.response.status = 200
    bottle.response.content_type = "application/json; charset=utf-8"
    bottle.response.set_header("Cache-Control", "no-store")
    return dumps(obj)


def register(app: bottle.Bottle, ctx) -> None:
    def batch_dir(batch_id: str) -> Path:
        try:
            d = ctx.batches.dir(batch_id)
        except PbiError:
            _not_found()
        if not (d / "results.json").is_file():
            _not_found()
        return d

    def pattern() -> str:
        return ctx.config.get("filing.folder_pattern") or mover.DEFAULT_PATTERN

    def body_json():
        try:
            n = int(bottle.request.environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            raise ValueError("请求长度无效") from None
        if n > MAX_SAVE_BYTES:
            raise ValueError("请求内容过大")
        raw = bottle.request.body.read(MAX_SAVE_BYTES + 1) if n > 0 else b""
        if not raw.strip():
            return {}
        try:
            return json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError):
            raise ValueError("请求体不是有效的 JSON") from None

    # -- pages and data ------------------------------------------------------------------------------
    @app.get("/b/<batch_id>")
    def to_page(batch_id):
        batch_dir(batch_id)
        bottle.redirect(f"/b/{quote(batch_id, safe='')}/", 301)

    @app.get("/b/<batch_id>/")
    @app.get("/b/<batch_id>/review.html")
    def page(batch_id):
        batch_dir(batch_id)
        target = ui_dir() / "review.html"
        if target.is_file():
            return _bytes(target.read_bytes(), "text/html; charset=utf-8")
        bottle.response.status = 404
        return _bytes(_MISSING_PAGE.encode("utf-8"), "text/html; charset=utf-8")

    @app.get("/b/<batch_id>/results.json")
    def results(batch_id):
        d = batch_dir(batch_id)
        record = transfer.record_id(d)                   # read first: an import in between shows as a difference
        data = _read_file(d / "results.json")
        if ctx.config.get("names.simplify_cn", True):    # batches identified before names were tidied
            try:
                res = json.loads(data)
                if tidy_results(res):
                    data = dumps(res).encode("utf-8")
            except (ValueError, AttributeError, TypeError):
                pass                                     # the page reports a broken file itself
        bottle.response.set_header(RECORD_HEADER, record)
        return _bytes(data, "application/json; charset=utf-8")

    def restore(batch_id: str, d: Path) -> None:
        """Photos put back from the Recycle Bin; the counts in the batch list change with them."""
        try:
            if mover.restore_deleted(d):
                ctx.batches.refresh_summary(batch_id)
        except (OSError, PbiError) as exc:
            log.warning("cannot look for restored photos: %s", exc)

    @app.get("/b/<batch_id>/decisions.json")
    def decisions(batch_id):
        d = batch_dir(batch_id)
        restore(batch_id, d)
        with batch_lock(d):          # behind a move that is running and a save sent before the page was loaded again
            record = transfer.record_id(d)
            try:
                data = _read_file(d / "decisions.json")   # 404 = none yet: the page starts with empty decisions
            except bottle.HTTPResponse as answer:
                answer.set_header(RECORD_HEADER, record)
                raise
        bottle.response.set_header(RECORD_HEADER, record)
        return _bytes(data, "application/json; charset=utf-8")

    @app.get("/b/<batch_id>/thumbs/<name>")
    def thumb(batch_id, name):
        if not THUMB_RE.match(name):
            _not_found()
        d = batch_dir(batch_id)
        try:
            data = (d / "thumbs" / name).read_bytes()
        except OSError:
            _not_found()
        return _bytes(data, "image/jpeg")

    @app.get("/b/<batch_id>/photo")
    def photo(batch_id):
        d = batch_dir(batch_id)
        try:
            gid = int(bottle.request.query.get("g", ""))
            idx = int(bottle.request.query.get("i", ""))
        except ValueError:
            _not_found()
        res = read_json(d / "results.json", {}) or {}
        group = next((g for g in res.get("groups") or [] if g.get("id") == gid), None)
        dec = read_decisions(d).get(str(gid))
        photos = [*((group or {}).get("photos") or []), *((dec.get("added") or []) if isinstance(dec, dict) else [])]
        v = bottle.request.query.get("v", "")       # which photo is meant: the numbers of added ones change
        if v and not (0 <= idx < len(photos) and str(photos[idx].get("fp") or "").startswith(v)):
            idx = next((i for i, p in enumerate(photos) if str(p.get("fp") or "").startswith(v)), -1)
        if group is None or not 0 <= idx < len(photos):
            _not_found()
        path = mover.current_path(d, photos[idx]["path"], gid)   # a confirmed group's photos have moved
        try:
            buf = io.BytesIO()
            side = FULL_SIDE if bottle.request.query.get("full") == "1" else PHOTO_SIDE
            load_image(path, max_side=side).save(buf, "JPEG", quality=90)
        except Exception as exc:
            log.info("cannot show photo %s: %s", long_path(path), exc)
            _not_found()
        return _bytes(buf.getvalue(), "image/jpeg")

    # -- decisions and moves (old contract: always 200) ------------------------------------------------
    def action(batch_id: str, fn):
        d = batch_dir(batch_id)
        try:
            page, data = bottle.request.get_header(RECORD_HEADER), body_json()
            with batch_lock(d):         # an import that is putting its record in place holds it too
                if page is not None and page != transfer.record_id(d):      # its group numbers mean other plants now
                    raise MoveRefused("这个批次的记录已经换成导入的记录，请重新加载页面")
                return _json_reply({"ok": True, **fn(d, data)})
        except PbiError as exc:
            if exc.status >= 500:
                log.warning("review %s failed: %s %s (%s)", bottle.request.path, exc.code, exc.message, exc.detail)
            return _json_reply({"ok": False, "error": exc.message})
        except (ValueError, KeyError, TypeError) as exc:
            msg = str(exc) if isinstance(exc, ValueError) and str(exc) else "请求内容不完整"
            return _json_reply({"ok": False, "error": msg})
        except OSError as exc:
            log.warning("review %s failed: %s", bottle.request.path, exc)
            return _json_reply({"ok": False, "error": f"文件操作失败：{exc.strerror or exc}"})

    def gid_of(data) -> str:
        if not isinstance(data, dict) or data.get("gid") in (None, ""):
            raise ValueError("缺少组号 gid")
        return str(data["gid"])

    def path_of(data) -> str:
        path = data.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("缺少照片路径 path")
        return path

    def photos_moved(batch_id: str, d: Path, reply: dict) -> dict:
        """The reply of an action that changed which photos the groups have, with all decisions: more
        than one group can be concerned."""
        try:
            ctx.batches.refresh_summary(batch_id)     # only the counts in the batch list
        except (OSError, PbiError) as exc:
            log.warning("cannot update batch.json: %s", exc)
        return {**reply, "decisions": read_decisions(d)}

    @app.post("/b/<batch_id>/aside")
    def aside(batch_id):
        def run(d, data):
            return photos_moved(batch_id, d, {"decision": mover.aside_photo(d, gid_of(data), path_of(data))})
        return action(batch_id, run)

    @app.post("/b/<batch_id>/assign")
    def assign(batch_id):
        def run(d, data):
            gid, paths = gid_of(data), data.get("paths")
            if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
                raise ValueError("缺少照片路径 paths")
            done, error = 0, ""
            for p in paths:
                try:
                    decision = mover.assign_photo(d, gid, p, take=bool(data.get("take")))
                    done += 1
                except PbiError as exc:
                    if not done:
                        raise
                    error = exc.message         # the photos before it are in the group
                    break
            return photos_moved(batch_id, d, {"decision": decision, "done": done, "error": error})
        return action(batch_id, run)

    @app.post("/b/<batch_id>/save")
    def save(batch_id):
        return action(batch_id, lambda d, data: {"decisions": mover.merge_page_save(d, data)})

    @app.get("/b/<batch_id>/position")
    def get_position(batch_id):
        pos = read_json(batch_dir(batch_id) / POSITION_FILE, {})
        return _json_reply(pos if isinstance(pos, dict) else {})

    @app.post("/b/<batch_id>/position")
    def set_position(batch_id):
        def run(d, data):
            pos = {"gid": gid_of(data)[:20], "filter": str(data.get("filter") or "todo")[:20], "time": now_iso()}
            write_json(d / POSITION_FILE, pos)
            return {}
        return action(batch_id, run)

    @app.post("/b/<batch_id>/target")
    def target(batch_id):
        """Where the photos of a group would go: the name of the species folder."""
        def run(d, data):
            decision = data.get("decision") if isinstance(data, dict) else None
            return mover.target_name(d, gid_of(data), decision or {}, resolver=ctx.names, pattern=pattern())
        return action(batch_id, run)

    @app.post("/b/<batch_id>/apply")
    def apply(batch_id):
        def run(d, data):
            decision = data.get("decision") if isinstance(data, dict) else None
            if decision is not None and not isinstance(decision, dict):
                raise ValueError("decision 格式不对")
            restore(batch_id, d)
            return {"decision": mover.apply_group(d, gid_of(data), decision, resolver=ctx.names,
                                                  pattern=pattern())}
        return action(batch_id, run)

    @app.post("/b/<batch_id>/undo")
    def undo(batch_id):
        def run(d, data):
            decision = mover.undo_group(d, gid_of(data))
            lost = decision.pop("raw_lost", None)
            return {"decision": decision, **({"raw_lost": lost} if lost else {})}

        return action(batch_id, run)

    @app.post("/b/<batch_id>/delete")
    def delete(batch_id):
        def run(d, data):
            gid, path = gid_of(data), path_of(data)
            decision, where = mover.delete_photo(d, gid, path)
            raw = mover.raw_of(path, mover.raw_files(os.path.dirname(path)))     # these are not deleted
            return photos_moved(batch_id, d, {"decision": decision, "where": where, "raw": len(raw)})
        return action(batch_id, run)
