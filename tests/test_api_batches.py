"""HTTP endpoints of owner C (SPEC 7.5 batches, 7.8 layers, 7.10 review page) on a live server with
fake sources and engine. Photos are generated in tmp_path; nothing outside tmp is touched."""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import pytest
from PIL import Image

from batch_helpers import make_ctx, photo_folder
from conftest import LiveServer
from fakes import FakePlantNet, make_jpeg
from florasort import mover
from florasort.app import shutdown, start_server
from florasort.fsutil import read_json, write_json
from florasort.pipeline import BatchOptions


@pytest.fixture
def server(tmp_path):
    """start(**overrides) -> LiveServer on a fake context (shut down after the test)."""
    made = []

    def start(**overrides):
        ctx = make_ctx(tmp_path / "home", **overrides)
        made.append(ctx)
        start_server(ctx)
        return LiveServer(ctx)

    yield start
    for ctx in made:
        shutdown(ctx)


@pytest.fixture
def folder(tmp_path) -> Path:
    return photo_folder(tmp_path / "photos")


def wait_job(srv: LiveServer, job_id: str, timeout=60) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, job = srv.json("GET", f"/api/jobs/{job_id}")
        assert status == 200
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def new_batch(srv: LiveServer, folder: Path, **body) -> str:
    status, out = srv.json("POST", "/api/batches", {"folder": str(folder), **body})
    assert status == 202, out
    job = wait_job(srv, out["job_id"])
    assert job["state"] == "done", job
    assert job["meta"]["batch_id"] == out["batch_id"]
    return out["batch_id"]


# -- /api/batches --------------------------------------------------------------------------------------
def test_preview_create_list_get(server, folder):
    srv = server()
    status, pv = srv.json("POST", "/api/batches/preview", {"folder": f'"{folder}"'})
    assert status == 200 and pv["photos"] == 12 and pv["new_photos"] == 12 and pv["est_groups"] == 4
    assert pv["bioclip"]["available"] is True
    bid = new_batch(srv, folder, botclip_mode="off", grouping={"level": "normal", "gap_s": 45, "max_n": 5})
    assert bid == pv["batch_id"]

    status, lst = srv.json("GET", "/api/batches")
    assert status == 200 and [b["batch_id"] for b in lst] == [bid]
    b = lst[0]
    assert b["job_id"] is None and b["groups"] == 4 and b["conf"]["高"] + b["conf"]["中"] + b["conf"]["低"] == 4
    assert b["incomplete"] is False and b["pending"] == {"plantnet": 0, "baidu": 0, "botclip": 0, "llm": 0}
    status, one = srv.json("GET", f"/api/batches/{bid}")
    assert status == 200 and one["batch_id"] == bid and one["job_id"] is None
    assert srv.json("GET", "/api/batches/nope-000000")[0] == 404


def test_create_errors(server, folder, tmp_path):
    srv = server()
    status, out = srv.json("POST", "/api/batches", {"folder": str(tmp_path / "missing")})
    assert status == 400 and out["error"]["code"] == "BAD_INPUT"
    status, out = srv.json("POST", "/api/batches", {"folder": ""})
    assert status == 400
    status, out = srv.json("POST", "/api/batches", {"folder": str(folder), "botclip_mode": "sometimes"})
    assert status == 400 and "Bot.CLIP" in out["error"]["message"]


def test_busy_run_and_delete(server, folder):
    srv = server(plantnet=FakePlantNet(delay=0.3))
    status, out = srv.json("POST", "/api/batches", {"folder": str(folder)})
    assert status == 202
    bid, job_id = out["batch_id"], out["job_id"]
    status, err = srv.json("POST", "/api/batches", {"folder": str(folder)})
    assert status == 409 and err["error"]["code"] == "BATCH_BUSY"
    status, lst = srv.json("GET", "/api/batches")
    assert lst[0]["job_id"] == job_id
    status, err = srv.json("DELETE", f"/api/batches/{bid}")
    assert status == 409
    assert srv.json("POST", f"/api/jobs/{job_id}/cancel")[0] == 200
    assert wait_job(srv, job_id)["state"] == "cancelled"
    assert srv.json("GET", f"/api/batches/{bid}")[1]["incomplete"] is True

    status, out = srv.json("POST", f"/api/batches/{bid}/run", {})             # continue
    assert status == 200 and set(out) == {"batch_id", "job_id"}
    assert wait_job(srv, out["job_id"])["state"] == "done"
    assert srv.json("GET", f"/api/batches/{bid}")[1]["incomplete"] is False

    status, err = srv.json("POST", f"/api/batches/{bid}/run", {"folder": str(folder.parent)})
    assert status == 400                                                       # another folder

    assert srv.json("DELETE", f"/api/batches/{bid}") == (200, {})
    assert srv.json("GET", f"/api/batches/{bid}")[0] == 404
    assert len(list(folder.glob("*.jpg"))) == 12                               # photos untouched


def test_run_retry_uses_stored_settings(server, folder):
    pn = FakePlantNet(quota_left=1)
    srv = server(plantnet=pn)
    bid = new_batch(srv, folder, project="all")
    assert srv.json("GET", f"/api/batches/{bid}")[1]["pending"]["plantnet"] == 3
    pn.refill(None)
    status, out = srv.json("POST", f"/api/batches/{bid}/run", {"retry": ["plantnet"]})
    assert status == 200
    job = wait_job(srv, out["job_id"])
    assert job["state"] == "done" and job["result"]["groups_refreshed"] == 3
    b = srv.json("GET", f"/api/batches/{bid}")[1]
    assert b["pending"]["plantnet"] == 0 and b["settings"]["project"] == "all"


def test_export(server, folder, tmp_path):
    srv = server()
    bid = new_batch(srv, folder)
    status, out = srv.json("POST", f"/api/batches/{bid}/export", {"kind": "groups"})
    assert status == 200
    path = Path(out["path"])
    # default: into the batch's own photo folder, named in Chinese
    assert path.parent == Path(folder) and path.name.startswith("鉴定组表_") and out["fallback"] is False
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert len(path.read_text(encoding="utf-8-sig").splitlines()) == 5
    status, out = srv.json("POST", f"/api/batches/{bid}/export", {"kind": "species"})
    assert status == 200 and Path(out["path"]).name.startswith("物种名录_")
    # a second run of the same folder does not treat the CSVs as photos
    pv = srv.json("POST", "/api/batches/preview", {"folder": str(folder)})[1]
    assert pv["photos"] > 0 and pv["new_photos"] == 0
    dest = tmp_path / "out"
    status, out = srv.json("POST", f"/api/batches/{bid}/export", {"kind": "species", "dest_dir": str(dest)})
    assert status == 200 and Path(out["path"]).parent == dest
    assert srv.json("POST", f"/api/batches/{bid}/export", {"kind": "xlsx"})[0] == 400
    assert srv.json("POST", f"/api/batches/{bid}/export", {"kind": "groups", "dest_dir": "relative"})[0] == 400


# -- review page ------------------------------------------------------------------------------------
def test_review_routes(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    status, hdrs, _ = srv.request("GET", f"/b/{bid}")
    assert status == 301 and hdrs["location"].endswith(f"/b/{bid}/")
    status, hdrs, body = srv.request("GET", f"/b/{bid}/")
    assert status == 200 and hdrs["content-type"].startswith("text/html") and b"<html" in body.lower()
    status, res = srv.json("GET", f"/b/{bid}/results.json")
    assert status == 200 and res == srv.ctx.batches.load_results(bid)
    assert srv.request("GET", f"/b/{bid}/decisions.json")[0] == 404           # none yet

    thumb = res["groups"][0]["photos"][0]["thumb"]
    status, hdrs, body = srv.request("GET", f"/b/{bid}/{thumb}")
    assert status == 200 and hdrs["content-type"] == "image/jpeg" and body[:2] == b"\xff\xd8"
    for bad in ("thumbs/zz.jpg", "thumbs/0123456789ABCDEF.jpg", "thumbs/0123456789abcdef.png",
                "thumbs/0123456789abcdef.jpg"):
        assert srv.request("GET", f"/b/{bid}/{bad}")[0] == 404

    status, hdrs, body = srv.request("GET", f"/b/{bid}/photo?g=1&i=0")
    assert status == 200 and hdrs["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(body)).size == (96, 72)
    for q in ("g=1&i=3", "g=99&i=0", "g=x&i=0", "g=1", "i=0", "g=1&i=-1"):
        assert srv.request("GET", f"/b/{bid}/photo?{q}")[0] == 404, q
    for path in ("/b/nope-000000/", "/b/nope-000000/results.json", "/b/nope-000000/photo?g=1&i=0"):
        assert srv.request("GET", path)[0] == 404
    assert srv.request("POST", "/b/nope-000000/save", {})[0] == 404


def test_review_save_apply_undo(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    res = srv.json("GET", f"/b/{bid}/results.json")[1]
    g1 = res["groups"][0]
    cand = g1["candidates"][0]
    decision = {"choice": "cand:0", "sci": cand["sci"], "cn": cand["cn"], "target": cand["target"]}

    status, out = srv.json("POST", f"/b/{bid}/save", {"1": decision, "2": {"choice": "skip"}})
    assert status == 200 and out["ok"] is True and out["decisions"]["2"] == {"choice": "skip"}
    assert srv.json("GET", f"/b/{bid}/decisions.json") == (200, out["decisions"])

    status, out = srv.json("POST", f"/b/{bid}/apply", {"gid": 1, "decision": decision})
    assert status == 200 and out["ok"] is True and out["decision"]["applied"]
    moved = out["decision"]["moved"]
    assert len(moved) == 3 and all(os.path.dirname(dst) == cand["target"] for _src, dst in moved)
    assert all(not os.path.exists(src) and os.path.exists(dst) for src, dst in moved)
    assert srv.request("GET", f"/b/{bid}/photo?g=1&i=0")[0] == 200            # served from its new place
    b = srv.json("GET", f"/api/batches/{bid}")[1]
    assert b["moved"] == 1

    status, out = srv.json("POST", f"/b/{bid}/apply", {"gid": 1, "decision": decision})
    assert status == 200 and out == {"ok": False, "error": "这一组已经移动过了"}
    status, out = srv.json("POST", f"/b/{bid}/save", {"1": {"choice": "skip"}})
    assert out["ok"] is True and out["decisions"]["1"]["applied"]              # move state stays
    status, out = srv.json("POST", f"/b/{bid}/undo", {"gid": "1"})
    assert status == 200 and out["ok"] is True and "applied" not in out["decision"]
    assert all(os.path.exists(src) and not os.path.exists(dst) for src, dst in moved)

    for body, msg in (({"gid": 2, "decision": {"choice": "skip"}}, "还没有选定"), ({}, "gid"),
                      ({"gid": 99, "decision": decision}, "找不到第 99 组")):
        status, out = srv.json("POST", f"/b/{bid}/apply", body)
        assert status == 200 and out["ok"] is False and msg in out["error"], out
    status, out = srv.json("POST", f"/b/{bid}/undo", {"gid": 2})
    assert out == {"ok": False, "error": "这一组还没有移动"}
    status, _h, body = srv.request("POST", f"/b/{bid}/save", b"not json", {"Content-Type": "application/json"})
    assert status == 200 and json.loads(body)["ok"] is False
    status, _h, _b = srv.request("POST", f"/b/{bid}/save", {}, token=False, cookie=True)
    assert status == 403                                                       # no X-PBI header


def test_review_delete_photo(server, folder, tmp_path, monkeypatch):
    srv = server()
    bid = new_batch(srv, folder)
    res = srv.json("GET", f"/b/{bid}/results.json")[1]
    photos = [p["path"] for p in res["groups"][0]["photos"]]
    n_groups, n_photos = (srv.json("GET", f"/api/batches/{bid}")[1][k] for k in ("groups", "photos"))
    trash_dir = tmp_path / "bin"
    trash_dir.mkdir()
    monkeypatch.setattr(mover.trash, "can_recycle", lambda p: True)
    monkeypatch.setattr(mover.trash, "recycle", lambda p: os.rename(p, trash_dir / os.path.basename(p)))

    status, out = srv.json("POST", f"/b/{bid}/delete", {"gid": 1, "path": photos[0]})
    fp = res["groups"][0]["photos"][0]["fp"]
    d = {"deleted": [photos[0]], "deleted_fp": {photos[0]: fp}}
    assert status == 200 and out == {"ok": True, "where": "bin", "raw": 0, "decision": d, "decisions": {"1": d}}
    assert srv.request("GET", f"/b/{bid}/photo?g=1&i=0")[0] == 404
    assert srv.request("GET", f"/b/{bid}/photo?g=1&i=1")[0] == 200              # the indexes stay as they were
    b = srv.json("GET", f"/api/batches/{bid}")[1]
    assert (b["groups"], b["photos"]) == (n_groups, n_photos - 1)
    for p in photos[1:]:
        assert srv.json("POST", f"/b/{bid}/delete", {"gid": "1", "path": p})[1]["ok"] is True
    b = srv.json("GET", f"/api/batches/{bid}")[1]
    assert (b["groups"], b["photos"]) == (n_groups - 1, n_photos - len(photos))
    assert srv.json("GET", f"/b/{bid}/decisions.json")[1]["1"]["gone"] is True

    os.rename(trash_dir / os.path.basename(photos[0]), photos[0])               # restored in Explorer
    assert srv.json("GET", f"/b/{bid}/decisions.json")[1]["1"]["deleted"] == photos[1:]
    b = srv.json("GET", f"/api/batches/{bid}")[1]
    assert (b["groups"], b["photos"]) == (n_groups, n_photos - len(photos) + 1)

    # back from the Recycle Bin while the page is open: confirming another group updates the batch list
    os.rename(trash_dir / os.path.basename(photos[1]), photos[1])
    sci = srv.json("GET", f"/b/{bid}/results.json")[1]["groups"][1]["candidates"][0]["sci"]
    out = srv.json("POST", f"/b/{bid}/apply", {"gid": 2, "decision": {"choice": "cand:0", "sci": sci}})[1]
    after = srv.json("GET", f"/api/batches/{bid}")[1]
    assert out["ok"] and after["photos"] == n_photos - len(photos) + 2 and after["moved"] == 1

    for body in ({"gid": 1}, {"gid": 1, "path": 5}, {"path": photos[0]}, {"gid": 1, "path": str(tmp_path / "x.jpg")}, []):
        status, out = srv.json("POST", f"/b/{bid}/delete", body)
        assert status == 200 and out["ok"] is False and out["error"], out
    assert srv.request("POST", f"/b/{bid}/delete", {"gid": 1, "path": photos[0]}, token=False, cookie=True)[0] == 403
    assert os.path.exists(photos[0])


# -- /api/layers -------------------------------------------------------------------------------------
def _library(srv: LiveServer, tmp_path: Path) -> None:
    root = tmp_path / "archive"
    for sci, color in (("Ficus hirta", (70, 150, 60)), ("Cymbidium ensifolium", (200, 60, 60))):
        for i in range(2):
            make_jpeg(root / sci / f"REF_{i}@{sci.replace(' ', '_')}.jpg", color, noise_seed=i)
    lib = srv.ctx.library
    lib.set_config([str(root)], [], None)
    lib.scan()
    srv.ctx.engine.embed([p["path"] for p in lib.photos], [p["fp"] for p in lib.photos])


def test_layers_build_import_export_delete(server, tmp_path, folder):
    srv = server()
    assert srv.json("GET", "/api/layers") == (200, [])
    assert srv.json("POST", "/api/layers/build", {"name": ""})[0] == 400
    assert srv.json("POST", "/api/layers/build", {"name": "x", "threshold": 2})[0] == 400

    _library(srv, tmp_path)
    engine, extra = srv.ctx.engine, tmp_path / "archive" / "Ficus hirta" / "REF_9@Ficus_hirta.jpg"
    make_jpeg(extra, (70, 150, 60), noise_seed=9)                         # a photo that has no features yet
    srv.ctx.library.scan()
    n, engine.releases = len(engine.embedded), 0
    status, out = srv.json("POST", "/api/layers/build", {"name": "云开山 2021", "alpha": 1.0, "threshold": 0.9,
                                                         "weight": 3.0})
    assert status == 200
    job = wait_job(srv, out["job_id"])
    assert job["state"] == "done", job
    assert len(engine.embedded) == n + 1 and engine.releases == 1          # it was computed first; the memory is free again
    status, layers = srv.json("GET", "/api/layers")
    assert status == 200 and len(layers) == 1
    item = layers[0]
    assert item["n_photos"] == 5
    assert item["name"] == "云开山 2021" and item["model_id"] == "fake-bioclip" and item["n_species"] == 2
    assert item["compatible"] is False                     # the fake model is not the active installed model

    dest = tmp_path / "exported"
    status, out = srv.json("POST", f"/api/layers/{quote(item['id'])}/export", {"dest_dir": str(dest)})
    assert status == 200 and Path(out["path"]).is_file() and Path(out["path"]).parent == dest
    data = Path(out["path"]).read_bytes()
    status, _h, body = srv.request("POST", "/api/layers/import", data,
                                   {"Content-Type": "application/octet-stream", "X-Filename": "copy.pbilayer.npz"})
    assert status == 200, body
    imported = json.loads(body)
    assert imported["id"] != item["id"] and imported["n_species"] == 2
    status, _h, body = srv.request("POST", "/api/layers/import", b"PK\x03\x04junk",
                                   {"Content-Type": "application/octet-stream", "X-Filename": "bad.npz"})
    assert status == 400

    bid = new_batch(srv, folder, layer_id=item["id"])                  # the layer is used by a batch
    res = srv.json("GET", f"/b/{bid}/results.json")[1]
    assert res["settings"]["layer_id"] == item["id"] and "图库学习" in res["sources"]

    assert srv.json("DELETE", f"/api/layers/{quote(imported['id'])}") == (200, {})
    assert [x["id"] for x in srv.json("GET", "/api/layers")[1]] == [item["id"]]
    assert srv.json("DELETE", "/api/layers/nope")[0] == 404


def test_review_with_chinese_batch_id(server, tmp_path):
    folder = photo_folder(tmp_path / "photos", name="2021.8.26-31 云开山（张三）")
    srv = server()
    bid = new_batch(srv, folder)
    assert bid.startswith("2021.8.26-31_云开山_张三_-")
    q = quote(bid)
    status, hdrs, _ = srv.request("GET", f"/b/{q}")
    assert status == 301 and hdrs["location"].endswith(f"/b/{q}/")
    assert srv.request("GET", f"/b/{q}/")[0] == 200
    status, res = srv.json("GET", f"/b/{q}/results.json")
    assert status == 200 and res["batch_id"] == bid and len(res["groups"]) == 4
    assert srv.request("GET", f"/b/{q}/photo?g=2&i=1")[0] == 200
    assert srv.json("GET", f"/api/batches/{q}")[1]["name"] == "2021.8.26-31 云开山（张三）"


# -- saved without starting ------------------------------------------------------------------------------
def test_save_without_starting_then_run_with_the_saved_options(server, folder):
    srv = server()
    body = {"folder": str(folder), "start": False, "use_bioclip": False, "botclip_mode": "off",
            "grouping": {"level": "loose", "gap_s": 30, "max_n": 4}}
    status, out = srv.json("POST", "/api/batches", body)
    assert status == 200 and out["job_id"] is None
    bid = out["batch_id"]
    assert srv.ctx.jobs.list() == [] and srv.ctx.plantnet.calls == []           # nothing ran
    [b] = srv.json("GET", "/api/batches")[1]
    assert b["draft"] is True and b["groups"] == 0 and b["photos"] == 12
    assert b["settings"]["use_bioclip"] is False and b["settings"]["grouping"] == {"level": "loose", "gap_s": 30.0, "max_n": 4}
    status, out = srv.json("POST", "/api/batches", {**body, "grouping": {"level": "strict", "gap_s": 50, "max_n": 4}})
    assert status == 200 and out["batch_id"] == bid                             # saving again replaces the options
    # started with an empty body: the saved options are used
    status, out = srv.json("POST", f"/api/batches/{quote(bid)}/run", {})
    assert status == 200 and wait_job(srv, out["job_id"])["state"] == "done"
    b = srv.json("GET", f"/api/batches/{quote(bid)}")[1]
    assert b["draft"] is False and b["groups"] == 4 and b["incomplete"] is False
    assert b["settings"]["grouping"] == {"level": "strict", "gap_s": 50, "max_n": 4, "similarity": "color"}
    assert b["settings"]["use_bioclip"] is False
    status, err = srv.json("POST", "/api/batches", body)                        # has groups now
    assert status == 409 and err["error"]["code"] == "BATCH_HAS_GROUPS"
    assert srv.json("GET", f"/api/batches/{quote(bid)}")[1]["groups"] == 4


def test_a_cancelled_first_run_keeps_its_options(server, folder):
    srv = server()
    bid, job = srv.ctx.runner.start(str(folder), BatchOptions(use_bioclip=False, project="all", gap_s=33))
    srv.ctx.jobs.cancel(job.id)
    assert job.wait(30)
    s = srv.ctx.batches.summary(bid)["settings"]
    assert s["project"] == "all" and s["grouping"]["gap_s"] == 33


# -- review position and old names -------------------------------------------------------------------------
def test_review_position_is_remembered(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    url = f"/b/{quote(bid)}/position"
    assert srv.json("GET", url) == (200, {})
    status, out = srv.json("POST", url, {"gid": 3, "filter": "unchosen"}, {"X-PBI": "1"})
    assert status == 200 and out == {"ok": True}
    status, pos = srv.json("GET", url)
    assert pos["gid"] == "3" and pos["filter"] == "unchosen"
    assert srv.json("POST", url, {"filter": "todo"}, {"X-PBI": "1"})[1]["ok"] is False          # no group
    assert srv.request("GET", "/b/nope-000000/position")[0] == 404


def test_results_saved_before_names_were_tidied(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    path = srv.ctx.batches.dir(bid) / "results.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    c = res["groups"][0]["candidates"][0]
    c.update(cn="華東瘤足蕨", cn_source="plantnet", target=str(folder / "Plagiogyria japonica 華東瘤足蕨"), target_exists=False)
    path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    status, got = srv.json("GET", f"/b/{quote(bid)}/results.json")
    c = got["groups"][0]["candidates"][0]
    assert c["cn"] == "华东瘤足蕨" and c["target"].endswith("Plagiogyria japonica 华东瘤足蕨")
    assert srv.ctx.batches.load_results(bid)["groups"][0]["candidates"][0]["cn"] == "华东瘤足蕨"
    srv.ctx.config.update({"names": {"simplify_cn": False}})
    assert srv.json("GET", f"/b/{quote(bid)}/results.json")[1]["groups"][0]["candidates"][0]["cn"] == "華東瘤足蕨"


def test_unreadable_decisions_are_not_reported_as_none(server, folder, monkeypatch):
    """404 means "no decisions yet" to the page; a file that is locked for a moment must not."""
    from florasort.server import api_review
    srv = server()
    bid = new_batch(srv, folder)
    url = f"/b/{quote(bid)}/decisions.json"
    assert srv.request("GET", url)[0] == 404
    (srv.ctx.batches.dir(bid) / "decisions.json").write_text('{"1": {"choice": "skip"}}', encoding="utf-8")
    real, fails = Path.read_bytes, [2]

    def locked(self):
        if self.name == "decisions.json" and fails[0]:
            fails[0] -= 1
            raise PermissionError(13, "in use")
        return real(self)
    monkeypatch.setattr(api_review.Path, "read_bytes", locked)
    status, got = srv.json("GET", url)
    assert status == 200 and got == {"1": {"choice": "skip"}}         # tried again
    fails[0] = 99
    assert srv.request("GET", url)[0] == 503


# -- photos taken out of their group ---------------------------------------------------------------------
def test_review_set_aside_assign_and_identify_again(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    res = srv.json("GET", f"/b/{bid}/results.json")[1]
    p1 = [p["path"] for p in res["groups"][0]["photos"]]
    n = srv.json("GET", f"/api/batches/{bid}")[1]["photos"]

    def summary():
        b = srv.json("GET", f"/api/batches/{bid}")[1]
        return b["groups"], b["photos"], b["aside"]

    out = srv.json("POST", f"/b/{bid}/aside", {"gid": 1, "path": p1[0]})[1]
    assert out["ok"] and out["decision"]["exclude"] == [p1[0]] and out["decisions"]["1"] == out["decision"]
    assert summary() == (4, n, 1)
    # the page's autosave cannot change it
    assert srv.json("POST", f"/b/{bid}/save", {"1": {"exclude": [], "choice": "skip"}})[1]["decisions"]["1"]["exclude"] == [p1[0]]
    out = srv.json("POST", f"/b/{bid}/assign", {"gid": 2, "paths": [p1[0]]})[1]
    assert out["ok"] and out["done"] == 1 and out["decision"]["added"][0]["path"] == p1[0]
    k = len(res["groups"][1]["photos"])
    assert srv.request("GET", f"/b/{bid}/photo?g=2&i={k}")[0] == 200 and srv.request("GET", f"/b/{bid}/photo?g=2&i={k + 1}")[0] == 404
    assert summary() == (4, n, 0)
    # not set aside any more; bad requests
    for route, body in (("assign", {"gid": 3, "paths": [p1[0]]}), ("assign", {"gid": 3, "paths": []}), ("assign", {"gid": 3}),
                        ("assign", {"gid": 99, "paths": [p1[0]]}), ("aside", {"gid": 1, "path": p1[0]}), ("aside", {"gid": 1})):
        assert srv.json("POST", f"/b/{bid}/{route}", body)[1]["ok"] is False
    # out of group 2 again, then identified anew: a group of its own
    assert srv.json("POST", f"/b/{bid}/aside", {"gid": 2, "path": p1[0]})[1]["ok"]
    status, job = srv.json("POST", f"/api/batches/{bid}/run", {"aside": [p1[0]]})
    assert status == 200 and wait_job(srv, job["job_id"])["result"]["groups_added"] == 1
    assert srv.json("GET", f"/api/jobs/{job['job_id']}")[1]["meta"]["aside"] is True
    g = srv.json("GET", f"/b/{bid}/results.json")[1]["groups"][-1]
    assert g["id"] == 5 and [p["path"] for p in g["photos"]] == [p1[0]] and g["candidates"]
    assert summary() == (5, n, 0)
    status, err = srv.json("POST", f"/api/batches/{bid}/run", {"aside": "x"})
    assert status == 400 and err["error"]["code"] == "BAD_INPUT"


def test_photos_being_identified_anew_stay_where_they_are(server, folder, monkeypatch):
    srv = server()
    bid = new_batch(srv, folder)
    path = srv.json("GET", f"/b/{bid}/results.json")[1]["groups"][0]["photos"][0]["path"]
    assert srv.json("POST", f"/b/{bid}/aside", {"gid": 1, "path": path})[1]["ok"]

    mover.claim(srv.ctx.batches.dir(bid), [path])
    for route, body in (("assign", {"gid": 2, "paths": [path]}), ("delete", {"gid": 1, "path": path})):
        out = srv.json("POST", f"/b/{bid}/{route}", body)[1]
        assert out["ok"] is False and "正在重新识别" in out["error"]
    assert os.path.exists(path)
    mover.claim(srv.ctx.batches.dir(bid), [])
    assert srv.json("POST", f"/b/{bid}/assign", {"gid": 2, "paths": [path]})[1]["ok"] is True


def test_photo_url_names_the_photo_it_means(server, folder):
    """The numbers of photos put into a group change when one of them leaves: v = its fingerprint."""
    srv = server()
    bid = new_batch(srv, folder)
    g1, g2 = srv.json("GET", f"/b/{bid}/results.json")[1]["groups"][:2]
    two, n = g2["photos"][:2], len(g1["photos"])
    for p in two:
        assert srv.json("POST", f"/b/{bid}/aside", {"gid": 2, "path": p["path"]})[1]["ok"]
    assert srv.json("POST", f"/b/{bid}/assign", {"gid": 1, "paths": [p["path"] for p in two]})[1]["done"] == 2
    url = f"/b/{bid}/photo?g=1&i={n + 1}&v={two[1]['fp'][:8]}"
    before = srv.request("GET", url)
    assert before[0] == 200
    assert srv.json("POST", f"/b/{bid}/aside", {"gid": 1, "path": two[0]["path"]})[1]["ok"]
    assert srv.request("GET", url)[2] == before[2] and srv.request("GET", f"/b/{bid}/photo?g=1&i={n + 1}")[0] == 404
    assert srv.request("GET", f"/b/{bid}/photo?g=1&i={n}&v={two[0]['fp'][:8]}")[0] == 404     # gone from this group


def test_batch_list_of_an_older_version_counts_photos_set_aside(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    d = srv.ctx.batches.dir(bid)
    path = srv.json("GET", f"/b/{bid}/results.json")[1]["groups"][0]["photos"][0]["path"]
    write_json(d / "decisions.json", {"1": {"choice": "skip", "exclude": [path]}})
    info = read_json(d / "batch.json")
    info.pop("aside")
    write_json(d / "batch.json", info)
    assert [b["aside"] for b in srv.json("GET", "/api/batches")[1]] == [1]


def test_batch_record_export_import_and_new_folder(server, folder, tmp_path):
    srv = server()
    bid = new_batch(srv, folder)
    out = srv.json("POST", f"/api/batches/{bid}/export", {"kind": "batch"})[1]
    assert out["fallback"] is False and os.path.basename(out["path"]).startswith("批次记录_") and os.path.dirname(out["path"]) == str(folder)
    status, err = srv.json("POST", "/api/batches/import", {"folder": str(folder)})
    assert status == 409 and err["error"]["code"] == "BATCH_EXISTS"
    assert srv.json("DELETE", f"/api/batches/{bid}")[0] == 200
    status, out = srv.json("POST", "/api/batches/import", {"folder": f'"{folder}"'})
    assert status == 200 and out["batch_id"] == bid and out["missing"] == 0
    moved = tmp_path / "elsewhere"
    os.rename(folder, moved)
    assert [b["folder_missing"] for b in srv.json("GET", "/api/batches")[1]] == [True]
    status, out = srv.json("POST", f"/api/batches/{bid}/folder", {"folder": str(moved)})
    assert status == 200 and out["folder"] == str(moved)
    b = srv.json("GET", "/api/batches")[1][0]
    assert b["folder"] == str(moved) and b["folder_missing"] is False
    assert srv.request("GET", f"/b/{bid}/photo?g=1&i=0")[0] == 200
    for path, body, code in (("/api/batches/import", {"folder": str(tmp_path / "nope")}, 400), ("/api/batches/import", {}, 400),
                             (f"/api/batches/{bid}/folder", {"folder": str(tmp_path / "nope")}, 400), ("/api/batches/none/folder", {"folder": str(moved)}, 404)):
        assert srv.json("POST", path, body)[0] == code


def test_merging_groups_on_the_review_page(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    res = srv.json("GET", f"/b/{bid}/results.json")[1]
    p1 = [p["path"] for p in res["groups"][0]["photos"]]
    assert srv.json("POST", f"/b/{bid}/assign", {"gid": 2, "paths": p1})[1]["ok"] is False
    out = srv.json("POST", f"/b/{bid}/assign", {"gid": 2, "paths": p1, "take": True})[1]
    assert out["ok"] and out["done"] == len(p1) and out["decisions"]["1"]["gone"] is True
    b = srv.json("GET", f"/api/batches/{bid}")[1]
    assert (b["groups"], b["aside"]) == (3, 0)
    out = srv.json("POST", f"/b/{bid}/assign", {"gid": 1, "paths": p1, "take": True})[1]
    assert out["done"] == len(p1) and "gone" not in out["decisions"]["1"] and srv.json("GET", f"/api/batches/{bid}")[1]["groups"] == 4


def test_names_api(server):
    srv = server()

    class Names:
        def find(self, q, extra):
            return [{"sci": q, "cn": extra.get("Ficus hirta", "")}]

        def chinese_name(self, sci):
            return ("粗葉榕", "inat") if sci.startswith("Ficus") else ("", "")

        def genus_label(self, name):
            return {"genus": "Ficus", "species": "Ficus sp."} if name.split()[0] == "Ficus" else None

        def chinese_genus(self, genus):
            return "榕屬"
    srv.ctx.names = Names()
    srv.ctx.checklists = type("C", (), {"cn_names": lambda self: {"Ficus hirta": "粗叶榕"}})()
    assert srv.json("GET", f"/api/names?q={quote('粗叶')}")[1] == {"names": [{"sci": "粗叶", "cn": "粗叶榕"}]}
    assert srv.json("GET", f"/api/names/cn?sci={quote('Ficus hirta Vahl')}")[1] == {"cn": "粗叶榕"}
    assert srv.json("GET", "/api/names/cn?sci=x")[1] == {"cn": ""}
    asked = []

    class Online(Names):
        def find(self, q, extra):
            return [{"sci": "Ficus hirta", "cn": "小血桐"}] if q == "血桐" else [{"sci": "Ficus hirta", "cn": q}]

        def find_online(self, q):
            asked.append(q)
            if q == "断网":
                raise OSError("offline")
            return [{"sci": "Ficus hirta", "cn": q}, {"sci": "Aaa bbb", "cn": q}, {"sci": "Macaranga tanarius", "cn": q}]

        def in_wcvp(self, name):
            return name == "Macaranga tanarius"

        def canonical_key(self, name):
            return "w:7"
    srv.ctx.names = Online()
    srv.ctx.checklists = type("C", (), {"cn_names": lambda self: {}, "species_keys": lambda self, cid: {"k": {"w:7"}}[cid]})()
    url = f"/api/names?q={quote('血桐')}"
    assert srv.json("GET", url)[1] == {"names": [{"sci": "Ficus hirta", "cn": "小血桐"}]} and not asked       # only when it is asked for
    got = srv.json("GET", url + "&online=1&checklist=k")[1]["names"]
    assert [(n["sci"], n["listed"]) for n in got] == [("Macaranga tanarius", True), ("Aaa bbb", False), ("Ficus hirta", False)]
    assert "listed" not in srv.json("GET", url + "&checklist=deleted")[1]["names"][0]
    srv.json("GET", f"/api/names?q={quote('粗叶榕')}&online=1")
    assert asked == ["血桐"]                                                # a species here has just this name
    Online.find = lambda self, q, extra: []
    assert srv.json("GET", f"/api/names?q={quote('断网')}&online=1")[1] == {"names": [], "failed": True}
    # when the name has been left (online=all) Wikidata is asked too
    Online.accepted, latin = lambda self, n: {"name": {"Mallotus chinensis": "Mallotus paniculatus"}.get(n, n)}, srv.ctx.latin
    latin.names.update(断网="Mallotus chinensis", 血桐="Ficus pumila")
    assert srv.json("GET", f"/api/names?q={quote('断网')}&online=1")[1]["names"] == [] and not latin.asked
    assert srv.json("GET", f"/api/names?q={quote('断网')}&online=all")[1] == {"names": [{"sci": "Mallotus paniculatus", "cn": "断网"}]}
    assert srv.json("GET", url + "&online=all")[1]["names"][0]["cn"] == "血桐" and "Ficus pumila" not in str(srv.json("GET", url + "&online=all"))      # iNaturalist knew it
    Online.find_online = lambda self, q: [{"sci": "Mallotus paniculatus", "cn": "小" + q}]
    assert srv.json("GET", f"/api/names?q={quote('断网')}&online=all")[1] == {"names": [{"sci": "Mallotus paniculatus", "cn": "断网"}]}       # there under another name
    latin.offline.add("别的")
    assert srv.json("GET", f"/api/names?q={quote('别的')}&online=all")[1]["failed"] is True and "failed" not in srv.json("GET", f"/api/names?q={quote('没有')}&online=all")[1]
    latin.genera.update(榕属="Ficus", 怪属="Nonsense")                                                                   # known to its genus only
    Online.genus_family = lambda self, g: "Moraceae" if g == "Ficus" else ""
    Online.find_online = lambda self, q: []
    assert srv.json("GET", f"/api/names?q={quote('榕属')}&online=all")[1] == {"names": [{"sci": "Ficus sp.", "cn": "榕属"}]}
    assert srv.json("GET", f"/api/names?q={quote('怪属')}&online=all")[1] == {"names": []}
    latin.offline.add("柃属")
    latin.wikidata = lambda *_a, **_kw: pytest.fail("asked twice")
    assert srv.json("GET", f"/api/names?q={quote('柃属')}&online=all")[1] == {"names": [], "failed": True}
    del latin.wikidata
    Online.find_online = lambda self, q: [{"sci": "Mallotus paniculatus", "cn": "小" + q}]
    srv.ctx.config.update({"names": {"inat_zh": False}})
    assert srv.json("GET", f"/api/names?q={quote('断网')}&online=all")[1]["names"][0]["cn"] == "小断网"         # switched off
    srv.ctx.config.update({"names": {"inat_zh": True}})
    srv.ctx.names = Names()
    srv.ctx.latin.chinese_of.update({"Eurya patentipila": "长毛柃（疏齿柃）", "Eurya": "柃属"})
    assert srv.json("GET", f"/api/names/cn?sci={quote('eurya patentipila Chun')}")[1] == {"cn": "长毛柃"}             # Wikidata, when nobody else has one
    for typed in ("Ficus sp.", "ficus", "FICUS SP. 1"):                     # known only to its genus
        assert srv.json("GET", f"/api/names/cn?sci={quote(typed)}")[1] == {"cn": "榕属"}, typed
    assert srv.json("GET", "/api/names/cn?sci=zzzzus")[1] == {"cn": ""}       # no such genus


def test_page_opened_before_an_import_cannot_write_into_the_new_record(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    srv.json("POST", f"/api/batches/{bid}/export", {"kind": "batch"})
    page = {"X-PBI-Record": ""}
    c = srv.json("GET", f"/b/{bid}/results.json")[1]["groups"][1]["candidates"][0]
    mine = {"2": {"choice": "cand:0", "sci": c["sci"], "cn": ""}}
    assert srv.json("POST", f"/b/{bid}/save", mine, headers=page)[1]["ok"]
    assert srv.json("POST", "/api/batches/import", {"folder": str(folder), "replace": True})[0] == 200
    out = srv.json("POST", f"/b/{bid}/save", mine, headers=page)[1]
    assert not out["ok"] and "重新加载" in out["error"] and srv.json("GET", f"/b/{bid}/decisions.json")[1] == {}
    def record(name):
        status, head, _body = srv.request("GET", f"/b/{bid}/{name}.json")
        return status, {k.lower(): v for k, v in dict(head).items()}["x-pbi-record"]
    status, now = record("decisions")
    assert status == 200 and len(now) == 32 and srv.json("POST", f"/b/{bid}/save", mine, headers={"X-PBI-Record": now})[1]["ok"]
    assert record("results") == (200, now)                                  # the page compares the two
    (srv.ctx.batches.dir(bid) / "decisions.json").unlink()
    assert record("decisions") == (404, now)


def test_import_waits_for_no_run(server, folder):
    """A run of this folder that began meanwhile is not mixed with the imported record."""
    srv = server(plantnet=FakePlantNet(delay=0.4))
    bid = new_batch(srv, folder)
    srv.json("POST", f"/api/batches/{bid}/export", {"kind": "batch"})
    srv.json("DELETE", f"/api/batches/{bid}")
    job = srv.json("POST", "/api/batches", {"folder": str(folder)})[1]["job_id"]
    status, err = srv.json("POST", "/api/batches/import", {"folder": str(folder), "replace": True})
    assert status == 409 and err["error"]["code"] == "BATCH_BUSY"
    assert srv.json("POST", f"/api/batches/{bid}/folder", {"folder": str(folder)})[1]["error"]["code"] == "BATCH_BUSY"
    srv.ctx.jobs.get(job).wait(60)


def test_target_folder_is_told_before_moving(server, folder):
    srv = server()
    bid = new_batch(srv, folder)
    dec = {"choice": "other", "sci": "Ficus hirta", "cn": "粗叶榕"}
    assert srv.json("POST", f"/b/{bid}/target", {"gid": 1, "decision": dec})[1] == {"ok": True, "folder": "Ficus hirta 粗叶榕", "stay": False}
    os.mkdir(folder / "Ficus hirta 五指毛桃")
    assert srv.json("POST", f"/b/{bid}/target", {"gid": 1, "decision": dec})[1]["folder"] == "Ficus hirta 五指毛桃"
    assert srv.json("POST", f"/b/{bid}/target", {"gid": 1, "decision": {}})[1]["ok"] is False


def test_page_action_that_waits_for_an_import(server, folder):
    """The old page's request arrives while the import holds the batch: it must not reach the new record."""
    import threading
    import time

    from florasort import transfer
    from florasort.batches import batch_lock
    srv = server()
    bid = new_batch(srv, folder)
    d, got = srv.ctx.batches.dir(bid), []
    t = threading.Thread(target=lambda: got.append(srv.json("POST", f"/b/{bid}/save", {"1": {"choice": "skip"}}, headers={"X-PBI-Record": ""})[1]))
    with batch_lock(d):
        t.start()
        time.sleep(0.3)
        (d / transfer.RECORD_ID).write_text("new", encoding="ascii")
    t.join(10)
    assert got[0]["ok"] is False and "重新加载" in got[0]["error"] and not (d / "decisions.json").exists()


def test_folder_that_cannot_be_written_to(server, folder, monkeypatch):
    """Asked about before the first run: its photos could be identified, but not moved."""
    from florasort.server import api_batches
    srv, asked = server(), []
    monkeypatch.setattr(api_batches, "why_read_only", lambda f: asked.append(f) or "没有写入权限")
    status, err = srv.json("POST", "/api/batches", {"folder": str(folder)})
    assert status == 409 and err["error"]["code"] == "FOLDER_READ_ONLY" and "没有写入权限" in err["error"]["message"]
    assert srv.json("GET", "/api/batches")[1] == []                       # nothing was begun
    status, out = srv.json("POST", "/api/batches", {"folder": str(folder), "start": False})        # only saved
    assert status == 200
    run = f"/api/batches/{out['batch_id']}/run"
    assert srv.json("POST", run, {})[1]["error"]["code"] == "FOLDER_READ_ONLY" and len(asked) == 2
    job = wait_job(srv, srv.json("POST", run, {"read_only_ok": True})[1]["job_id"])
    assert job["state"] == "done" and len(asked) == 2
    assert wait_job(srv, srv.json("POST", run, {})[1]["job_id"])["state"] == "done" and len(asked) == 2     # it has groups: known
    assert srv.json("POST", "/api/batches", {"folder": str(folder / "nope")})[1]["error"]["code"] == "BAD_INPUT"


def test_photo_in_full_size(server, tmp_path):
    """The large view gets 2400 px; zoomed in it asks for all there are."""
    import io

    from PIL import Image
    d = tmp_path / "big"
    d.mkdir()
    ex = Image.Exif()
    ex[0x0112] = 6                                                     # held upright
    Image.new("RGB", (3000, 2000), (40, 120, 40)).save(d / "a.jpg", exif=ex)
    srv = server()
    bid = new_batch(srv, d)
    size = lambda q: Image.open(io.BytesIO(srv.request("GET", f"/b/{bid}/photo?g=1&i=0{q}")[2])).size
    assert size("") == size("&full=0") == (1600, 2400) and size("&full=1") == (2000, 3000)
    assert srv.request("GET", f"/b/{bid}/photo?g=9&i=0&full=1")[0] == 404
