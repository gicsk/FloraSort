"""Batch pipeline end to end with fake sources and engine (SPEC 6.1 / 6.2, test plan
`test_pipeline_fake`): schema of results.json, incremental runs, cancel / resume, Pl@ntNet quota ->
pending -> retry, Pl@ntNet-only mode, Bot.CLIP modes, checklist flag, Chinese name priority,
gallery, learned layer, thumbnails.

Photos are small generated JPEGs in tmp_path (tests/batch_helpers.photo_folder); a file name tag
``@Genus_epithet`` makes every fake source answer that species.
"""
from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest

from batch_helpers import PLANTS, FakeChecklists, FakeResolver, make_ctx, photo_folder
from fakes import FakeBotAI, FakeEngine, FakePlantNet, make_jpeg, name_vector
from florasort import batches, mover
from florasort.app import shutdown
from florasort.batches import batch_id, read_decisions, write_decisions
from florasort.errors import Conflict, PbiError, QuotaExhausted
from florasort.fsutil import read_json, write_json
from florasort.layers import LayerStore
from florasort.pipeline import STAGES, BatchOptions, Identifier

CAND_KEYS = {"sci", "aliases", "cn", "cn_source", "family", "family_cn", "accepted", "share", "evidence",
             "in_checklist", "gallery_ref", "gallery_sim", "related", "target", "target_exists",
             "archive_target", "target_note"}
GROUP_KEYS = {"id", "photos", "confidence", "calibrated", "status", "errors", "plantnet_error", "candidates",
              "sources"}
TOP_KEYS = {"schema", "app_version", "batch_id", "folder", "created", "updated", "incomplete", "settings",
            "project", "checklist", "learn", "sources", "pending", "groups"}


@pytest.fixture
def home(tmp_path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def folder(tmp_path) -> Path:
    return photo_folder(tmp_path / "photos")


@pytest.fixture
def make(home):
    """make(**overrides) -> context with fakes; every context is shut down after the test."""
    made = []

    def _make(**overrides):
        ctx = make_ctx(home, **overrides)
        made.append(ctx)
        return ctx

    yield _make
    for ctx in made:
        shutdown(ctx)


def run(ctx, folder, *, state="done", timeout=60, **opts):
    bid, job = ctx.runner.start(str(folder), BatchOptions(**opts))
    assert job.wait(timeout), "batch job did not finish"
    info = job.to_dict()
    assert info["state"] == state, info
    return bid, info


def results(ctx, bid) -> dict:
    return ctx.batches.load_results(bid)


def tag_of(photo: dict) -> str:
    stem = Path(photo["path"]).stem
    return stem.split("@", 1)[1].replace("_", " ")


# -- a full run ---------------------------------------------------------------------------------------
def test_full_run_writes_schema_2(make, folder, home):
    ctx = make(engine=FakeEngine(cache_dir=home / "cache", model_id="bioclip-2"))   # calibrated model
    bid, info = run(ctx, folder)
    assert bid == batch_id(folder)
    assert info["result"]["groups_added"] == 4 and info["result"]["pending"] == {"plantnet": 0, "baidu": 0, "botclip": 0, "llm": 0}
    assert [s["key"] for s in info["stages"]] == ["scan", "embed", "group", "identify", "botclip", "llm", "names"]

    res = results(ctx, bid)
    assert TOP_KEYS <= set(res)
    assert res["schema"] == 2 and res["batch_id"] == bid and res["incomplete"] is False
    assert os.path.normcase(res["folder"]) == os.path.normcase(str(folder))
    assert res["sources"] == ["Pl@ntNet", "BioCLIP·全库"] and res["project"] == "k-china"
    assert res["pending"] == {"plantnet": [], "baidu": [], "botclip": [], "llm": []}
    s = res["settings"]
    assert s["model_id"] == "bioclip-2" and s["project"] == "k-china" and s["botclip_mode"] == "off"
    assert s["checklist_id"] is None and s["layer_id"] is None
    assert s["grouping"] == {"level": "normal", "gap_s": 300, "max_n": 30, "similarity": "bioclip"}

    groups = res["groups"]
    assert [g["id"] for g in groups] == [1, 2, 3, 4]
    thumbs = ctx.batches.dir(bid) / "thumbs"
    for g, (sci, _color) in zip(groups, PLANTS):
        assert GROUP_KEYS <= set(g)
        assert len(g["photos"]) == 3 and {tag_of(p) for p in g["photos"]} == {sci}
        for p in g["photos"]:
            assert set(p) >= {"path", "fp", "thumb", "time", "gps"}
            assert len(p["fp"]) == 20 and p["thumb"] == f"thumbs/{p['fp'][:16]}.jpg"
            assert (thumbs / f"{p['fp'][:16]}.jpg").is_file()
            assert p["time"].startswith("2021-08-30 10:") and p["gps"] == pytest.approx([22.31, 111.6], abs=1e-3)
        assert g["status"] == {"plantnet": "done", "bioclip": "done", "botclip": "off", "llm": "off"}
        assert g["errors"] == {"plantnet": "", "botclip": ""} and g["plantnet_error"] == ""
        assert g["confidence"] == "高" and g["calibrated"] is True
        top = g["candidates"][0]
        assert CAND_KEYS <= set(top)
        assert top["sci"] == sci and top["in_checklist"] is None
        assert set(top["evidence"]) == {"Pl@ntNet", "BioCLIP·全库"}
        assert top["evidence"]["Pl@ntNet"] == {"p": 0.62, "rank": 1} and top["evidence"]["BioCLIP·全库"]["rank"] == 1
        assert top["related"] and top["related"][0].startswith("https://bs.plantnet.org/image/s/")
        assert top["target"] == os.path.join(res["folder"], f"{sci} {top['cn']}".strip())
        assert top["target_exists"] is False and top["archive_target"] == ""
        assert set(g["sources"]) == {"Pl@ntNet", "BioCLIP·全库"}
        assert g["sources"]["Pl@ntNet"][0] == [0, 0.62]
        assert abs(sum(c["share"] for c in g["candidates"]) - 1) < 0.02
    # Chinese names come from Pl@ntNet's common names here (no checklist, no library)
    assert groups[0]["candidates"][0]["cn"] == "粗叶榕" and groups[0]["candidates"][0]["cn_source"] == "plantnet"

    info = read_json(ctx.batches.dir(bid) / "batch.json")
    assert info["groups"] == 4 and info["conf"] == {"高": 4, "中": 0, "低": 0} and info["incomplete"] is False
    assert info["settings"] == s
    assert ctx.batches.find_by_folder(str(folder)) == bid


def test_rerun_appends_only_new_photos(make, folder):
    pn, engine = FakePlantNet(), FakeEngine(cache_dir=None)
    ctx = make(plantnet=pn, engine=engine)
    bid, _ = run(ctx, folder)
    first = results(ctx, bid)["groups"]
    n_calls, n_embedded = len(pn.calls), len(engine.embedded)
    assert n_calls == 4 and n_embedded == 12

    _bid, info = run(ctx, folder)                                  # nothing new: nothing recomputed
    assert info["result"]["groups_added"] == 0 and len(pn.calls) == n_calls

    photo_folder(folder.parent, [("Smilax china", (120, 40, 160))], start_minute=40, start_index=13)
    bid2, info = run(ctx, folder)
    assert bid2 == bid and info["result"]["groups_added"] == 1 and info["result"]["groups_refreshed"] == 0
    groups = results(ctx, bid)["groups"]
    assert [g["id"] for g in groups] == [1, 2, 3, 4, 5]
    assert groups[:4] == first                                     # earlier groups untouched
    assert groups[4]["candidates"][0]["sci"] == "Smilax china" and len(groups[4]["photos"]) == 3
    assert len(pn.calls) == n_calls + 1 and len(engine.embedded) == n_embedded + 3
    assert all(g["calibrated"] is False for g in groups)            # fake model: not calibrated


def test_refresh_skips_moved_groups_and_remaps_decisions(make, folder):
    ctx = make()
    bid, _ = run(ctx, folder)
    bdir = ctx.batches.dir(bid)
    groups = results(ctx, bid)["groups"]
    mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=ctx.names)
    second = groups[1]["candidates"][1]["sci"]
    write_decisions(bdir, {**read_decisions(bdir), "2": {"choice": "cand:1", "sci": second, "target": "old"}})

    _bid, info = run(ctx, folder, refresh=True)
    assert info["result"]["groups_refreshed"] == 3 and info["result"]["groups_added"] == 0
    after = results(ctx, bid)["groups"]
    assert after[0] == groups[0]                                   # moved group kept as it was
    d = read_decisions(bdir)
    assert d["1"]["applied"]
    idx = next(i for i, c in enumerate(after[1]["candidates"]) if c["sci"] == second)
    assert d["2"]["choice"] == f"cand:{idx}" and d["2"]["target"] == after[1]["candidates"][idx]["target"]


def test_second_start_while_running_is_busy(make, folder):
    ctx = make(plantnet=FakePlantNet(delay=0.4))
    bid, job = ctx.runner.start(str(folder), BatchOptions())
    with pytest.raises(Conflict) as ei:
        ctx.runner.start(str(folder), BatchOptions())
    assert ei.value.code == "BATCH_BUSY"
    ctx.jobs.cancel(job.id)
    assert job.wait(30)


# -- cancel / resume ------------------------------------------------------------------------------------
def test_cancel_then_resume(make, tmp_path):
    plants = PLANTS + [("Smilax china", (120, 40, 160)), ("Litsea cubeba", (30, 200, 200)),
                       ("Ilex asprella", (90, 90, 90)), ("Psychotria asiatica", (250, 120, 0))]
    folder = photo_folder(tmp_path / "photos", plants)
    ctx = make(plantnet=FakePlantNet(delay=0.25))
    bid, job = ctx.runner.start(str(folder), BatchOptions())
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        d = job.to_dict()
        stage = next((s for s in d["stages"] if s["key"] == "identify"), None)
        if d["stage"] == "identify" and stage and (stage["done"] or 0) >= 2:
            break
        time.sleep(0.02)
    ctx.jobs.cancel(job.id)
    assert job.wait(30) and job.to_dict()["state"] == "cancelled"
    res = results(ctx, bid)
    assert res["incomplete"] is True
    done = len(res["groups"])
    assert 2 <= done < 8
    assert ctx.batches.summary(bid)["incomplete"] is True

    _bid, info = run(ctx, folder)                                  # continue where it stopped
    res = results(ctx, bid)
    assert res["incomplete"] is False and len(res["groups"]) == 8
    assert info["result"]["groups_added"] == 8 - done
    assert [g["id"] for g in res["groups"]] == list(range(1, 9))
    tags = [sorted({tag_of(p) for p in g["photos"]}) for g in res["groups"]]
    assert sorted(t[0] for t in tags) == sorted(s for s, _ in plants) and all(len(t) == 1 for t in tags)


# -- Pl@ntNet quota -> pending -> retry ------------------------------------------------------------------
def test_plantnet_quota_marks_pending_then_retry(make, folder):
    pn = FakePlantNet(quota_left=2)
    ctx = make(plantnet=pn)
    bid, info = run(ctx, folder)
    assert any("Pl@ntNet" in w and "待补跑" in w for w in info["warnings"])
    res = results(ctx, bid)
    st = [g["status"]["plantnet"] for g in res["groups"]]
    assert sorted(st) == ["done", "done", "pending", "pending"]
    pending = [g["id"] for g in res["groups"] if g["status"]["plantnet"] == "pending"]
    assert res["pending"]["plantnet"] == pending and info["result"]["pending"]["plantnet"] == 2
    for g in res["groups"]:
        assert g["status"]["bioclip"] == "done" and g["candidates"]       # other sources still answer
        if g["id"] in pending:
            assert g["plantnet_error"] and "Pl@ntNet" not in g["sources"] and g["confidence"] != "高"
    assert ctx.batches.summary(bid)["pending"] == {"plantnet": 2, "baidu": 0, "botclip": 0, "llm": 0}

    pn.refill(None)
    calls = len(pn.calls)
    _bid, info = run(ctx, folder, retry=["plantnet"])
    assert info["result"]["groups_refreshed"] == 2 and len(pn.calls) == calls + 2
    res = results(ctx, bid)
    assert [g["status"]["plantnet"] for g in res["groups"]] == ["done"] * 4
    assert res["pending"] == {"plantnet": [], "baidu": [], "botclip": [], "llm": []}
    assert all(g["confidence"] == "高" and "Pl@ntNet" in g["sources"] for g in res["groups"])


def test_plantnet_auth_error_stops_and_marks_pending(make, folder):
    from florasort.errors import Upstream

    class FailingPlantNet(FakePlantNet):
        def identify(self, paths, fps, project, **kw):
            raise Upstream("Pl@ntNet 拒绝了这个 Key", code="PLANTNET_AUTH")

    ctx = make(plantnet=FailingPlantNet())
    bid, info = run(ctx, folder)
    res = results(ctx, bid)
    assert all(g["status"]["plantnet"] == "pending" for g in res["groups"])
    assert all(g["errors"]["plantnet"] == "Pl@ntNet 拒绝了这个 Key" for g in res["groups"])


# -- Pl@ntNet only ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("engine_kw, opts", [({"available": False}, {}), ({}, {"use_bioclip": False})])
def test_plantnet_only_groups_by_colour(make, folder, engine_kw, opts):
    engine = FakeEngine(cache_dir=None, **engine_kw)
    ctx = make(engine=engine)
    bid, info = run(ctx, folder, **opts)
    res = results(ctx, bid)
    assert res["settings"]["grouping"]["similarity"] == "color" and res["settings"]["model_id"] is None
    assert res["sources"] == ["Pl@ntNet"]
    assert len(res["groups"]) == 4 and engine.embedded == []
    for g, (sci, _c) in zip(res["groups"], PLANTS):
        assert {tag_of(p) for p in g["photos"]} == {sci}
        assert g["status"] == {"plantnet": "done", "bioclip": "off", "botclip": "off", "llm": "off"}
        assert g["candidates"][0]["sci"] == sci and set(g["sources"]) == {"Pl@ntNet"}
        assert g["confidence"] == "中"                                # Pl@ntNet alone, p >= 0.5
    if engine_kw:
        assert any("BioCLIP" in w for w in info["warnings"])


def test_no_source_at_all_is_an_error(make, folder):
    ctx = make(plantnet=FakePlantNet(configured=False), engine=FakeEngine(cache_dir=None, available=False))
    bid, info = run(ctx, folder, state="error")
    assert info["error"]["code"] == "NO_KEY"


def test_bioclip_only_without_plantnet_key(make, folder):
    ctx = make(plantnet=FakePlantNet(configured=False))
    bid, info = run(ctx, folder)
    res = results(ctx, bid)
    assert res["sources"] == ["BioCLIP·全库"] and res["project"] is None
    assert any("Pl@ntNet" in w for w in info["warnings"])
    for g, (sci, _c) in zip(res["groups"], PLANTS):
        assert g["status"]["plantnet"] == "off" and g["candidates"][0]["sci"] == sci


def test_project_none_is_kept(make, folder):
    pn = FakePlantNet()
    ctx = make(plantnet=pn)
    bid, _ = run(ctx, folder, project="none")
    res = results(ctx, bid)
    assert pn.calls == [] and res["project"] == "none" and res["settings"]["project"] == "none"


# -- Bot.CLIP ------------------------------------------------------------------------------------------
def _uncertain_plantnet(folder: Path) -> FakePlantNet:
    """Pl@ntNet disagrees (weakly) with BioCLIP on the 3rd plant, so that group is not 高."""
    stems = [p.stem for p in sorted(folder.glob("*@Lantana_camara.jpg"))]
    return FakePlantNet({s: [("Smilax china", 0.3), ("Litsea cubeba", 0.1)] for s in stems})


def test_botclip_uncertain_only_asks_medium_and_low_groups(make, folder):
    bot = FakeBotAI()
    ctx = make(plantnet=_uncertain_plantnet(folder), botai=bot)
    bid, info = run(ctx, folder, botclip_mode="uncertain")
    res = results(ctx, bid)
    conf = {g["id"]: g["confidence"] for g in res["groups"]}
    asked = [g["id"] for g in res["groups"] if g["status"]["botclip"] == "done"]
    assert asked == [g for g, c in conf.items() if c != "高"] == [3]
    g3 = res["groups"][2]
    assert len(bot.calls) == 2 and bot.calls == [p["fp"] for p in g3["photos"][:2]]   # 2 photos per group
    assert "Bot.CLIP" in g3["sources"] and g3["calibrated"] is False
    assert g3["candidates"][0]["sci"] == "Lantana camara"
    assert "Bot.CLIP" in g3["candidates"][0]["evidence"]
    for g in res["groups"]:
        if g["id"] != 3:
            assert g["status"]["botclip"] == "skipped" and "Bot.CLIP" not in g["sources"]
    assert res["settings"]["botclip_mode"] == "uncertain"
    assert "Bot.CLIP" in res["sources"]

    _bid, info = run(ctx, folder, botclip_mode="uncertain")         # nothing left to ask
    assert len(bot.calls) == 2


def test_botclip_fallback_stands_in_for_plantnet(make, folder):
    pn, bot = FakePlantNet(quota_left=2), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="fallback")
    groups = results(ctx, bid)["groups"]
    st = [(g["status"]["plantnet"], g["status"]["botclip"]) for g in groups]
    done = [g for g in groups if g["status"]["plantnet"] == "done"]
    left = [g for g in groups if g["status"]["plantnet"] == "pending"]
    assert len(done) == len(left) == 2 and len(bot.calls) == 4, st
    assert all(g["status"]["botclip"] == "skipped" and g["confidence"] == "高" for g in done)
    # Bot.CLIP and BioCLIP agree: 高, but not calibrated; still to be asked at Pl@ntNet
    assert all(g["status"]["botclip"] == "done" and (g["confidence"], g["calibrated"]) == ("高", False) for g in left)

    pn.refill()
    _b, info = run(ctx, folder, botclip_mode="fallback", retry=["plantnet"])
    assert info["result"]["groups_refreshed"] == 2 and len(bot.calls) == 4          # what was asked is kept
    groups = results(ctx, bid)["groups"]
    assert all(g["status"]["plantnet"] == "done" for g in groups)
    assert sum("Bot.CLIP" in g["sources"] for g in groups) == 2


def test_botclip_fallback_leaves_groups_with_a_plantnet_answer_alone(make, folder):
    bot = FakeBotAI()
    ctx = make(plantnet=_uncertain_plantnet(folder), botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="fallback")
    g3 = results(ctx, bid)["groups"][2]
    assert g3["confidence"] != "高" and g3["status"]["botclip"] == "skipped" and bot.calls == []
    run(ctx, folder, botclip_mode="uncertain")                       # switched later: now it is asked
    assert len(bot.calls) == 2


def test_botclip_fallback_pending_is_dropped_once_plantnet_answered(make, folder):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI(limit=2)
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="fallback", use_bioclip=False)
    assert results(ctx, bid)["pending"] == {"plantnet": [1, 2, 3, 4], "baidu": [], "botclip": [2, 3, 4], "llm": []}
    pn.refill()
    run(ctx, folder, botclip_mode="fallback", use_bioclip=False, retry=["plantnet"])
    res = results(ctx, bid)
    assert res["pending"] == {"plantnet": [], "baidu": [], "botclip": [], "llm": []}
    assert [g["status"]["botclip"] for g in res["groups"]] == ["done", "skipped", "skipped", "skipped"]


def test_botclip_all_mode_asks_every_group(make, folder):
    bot = FakeBotAI()
    ctx = make(botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="all")
    res = results(ctx, bid)
    assert len(bot.calls) == 8
    assert all(g["status"]["botclip"] == "done" and "Bot.CLIP" in g["sources"] for g in res["groups"])
    assert all(g["calibrated"] is False for g in res["groups"])
    assert all(g["confidence"] == "高" for g in res["groups"])


def test_botclip_daily_limit_then_retry(make, folder):
    stems = [p.stem for p in folder.glob("*.jpg")]
    pn = FakePlantNet({s: [("Smilax china", 0.3)] for s in stems})   # every group 中
    bot = FakeBotAI(limit=3)
    ctx = make(plantnet=pn, botai=bot)
    bid, info = run(ctx, folder, botclip_mode="uncertain")
    res = results(ctx, bid)
    st = [g["status"]["botclip"] for g in res["groups"]]
    assert st == ["done", "pending", "pending", "pending"]
    assert any("Bot.CLIP" in w and "待补跑" in w for w in info["warnings"])
    assert res["pending"]["botclip"] == [2, 3, 4]

    bot.refill()
    _bid, info = run(ctx, folder, botclip_mode="uncertain", retry=["botclip"])
    res = results(ctx, bid)
    assert [g["status"]["botclip"] for g in res["groups"]] == ["done"] * 4
    assert res["pending"]["botclip"] == []


def test_botclip_without_key_warns(make, folder):
    ctx = make(botai=FakeBotAI(configured=False))
    bid, info = run(ctx, folder, botclip_mode="all")
    assert any("BotAI" in w for w in info["warnings"])
    assert all(g["status"]["botclip"] == "off" for g in results(ctx, bid)["groups"])


# -- checklist, names, gallery, layer ---------------------------------------------------------------
def test_checklist_flag_and_chinese_name_priority(make, folder):
    lists = FakeChecklists({"yk-0001": ("云开山", ["Ficus hirta", "Schefflera heptaphylla", "Bidens pilosa"],
                                        {"Ficus hirta": "粗叶榕（名录）"})})
    ctx = make(checklists=lists)
    bid, _ = run(ctx, folder, checklist_id="yk-0001")
    res = results(ctx, bid)
    assert res["checklist"] == "云开山"
    assert res["settings"]["checklist_id"] == "yk-0001" and res["settings"]["checklist_name"] == "云开山"
    assert res["sources"] == ["Pl@ntNet", "BioCLIP·名录内", "BioCLIP·全库"]
    tops = {g["candidates"][0]["sci"]: g["candidates"][0] for g in res["groups"]}
    fh = tops["Ficus hirta"]
    assert fh["in_checklist"] is True and fh["cn"] == "粗叶榕（名录）" and fh["cn_source"] == "checklist"
    assert "BioCLIP·名录内" in fh["evidence"]
    assert fh["target"].endswith("Ficus hirta 粗叶榕（名录）")
    assert tops["Bidens pilosa"]["in_checklist"] is True
    ce = tops["Cymbidium ensifolium"]
    assert ce["in_checklist"] is False and ce["cn"] == "建兰" and ce["cn_source"] == "plantnet"


def test_missing_checklist_warns_and_continues(make, folder):
    ctx = make(checklists=FakeChecklists({}))
    bid, info = run(ctx, folder, checklist_id="gone-0000")
    assert any("名录" in w for w in info["warnings"])
    res = results(ctx, bid)
    assert res["settings"]["checklist_id"] is None and res["groups"][0]["candidates"][0]["in_checklist"] is None


def test_remote_chinese_names_fill_the_gaps(make, folder):
    stems = [p.stem for p in folder.glob("*@Ficus_hirta.jpg")]
    pn = FakePlantNet({s: [("Ilex rotunda", 0.7)] for s in stems})    # not a known species: no Chinese name
    resolver = FakeResolver(remote={"Ilex rotunda": ("铁冬青", "inat")})
    ctx = make(plantnet=pn, names=resolver, engine=FakeEngine(cache_dir=None, available=False))
    bid, info = run(ctx, folder)
    g1 = results(ctx, bid)["groups"][0]
    c = g1["candidates"][0]
    assert c["sci"] == "Ilex rotunda" and c["cn"] == "铁冬青" and c["cn_source"] == "inat"
    assert c["target"].endswith("Ilex rotunda 铁冬青")
    assert any("Ilex rotunda" in call for call in resolver.remote_calls)


def _library(ctx, tmp_path) -> Path:
    """Reference library: <root>/桑科 Moraceae/Ficus hirta 五指毛桃/ with 2 tagged photos (and one
    Cymbidium photo in a folder without a Chinese name), embedded with the context's engine."""
    root = tmp_path / "archive"
    sp = root / "桑科 Moraceae" / "Ficus hirta 五指毛桃"
    for i in range(2):
        make_jpeg(sp / f"REF_{i}@Ficus_hirta.jpg", (70, 150, 60), taken="2020:05:01 10:00:00", noise_seed=100 + i)
    make_jpeg(root / "兰科 Orchidaceae" / "Cymbidium ensifolium" / "REF_9@Cymbidium_ensifolium.jpg", (200, 60, 60),
              taken="2020:05:01 11:00:00", noise_seed=109)
    ctx.library.set_config([str(root)], [], None)
    ctx.library.scan()
    photos = ctx.library.photos
    assert len(photos) == 3
    ctx.engine.embed([p["path"] for p in photos], [p["fp"] for p in photos])
    return root


def test_gallery_library_names_and_archive_target(make, folder, tmp_path):
    ctx = make()
    root = _library(ctx, tmp_path)
    bid, _ = run(ctx, folder)
    res = results(ctx, bid)
    fh = res["groups"][0]["candidates"][0]
    assert fh["sci"] == "Ficus hirta"
    assert fh["cn"] == "五指毛桃" and fh["cn_source"] == "library"          # library beats Pl@ntNet
    assert fh["gallery_sim"] is not None and fh["gallery_sim"] > 0.5
    assert fh["gallery_ref"].startswith("thumbs/") and (ctx.batches.dir(bid) / fh["gallery_ref"]).is_file()
    assert fh["archive_target"] == str(root / "桑科 Moraceae" / "Ficus hirta 五指毛桃")
    assert fh["target_note"] == ""
    ce = res["groups"][1]["candidates"][0]
    assert ce["sci"] == "Cymbidium ensifolium" and ce["gallery_sim"] > 0.5
    assert ce["archive_target"] == str(root / "兰科 Orchidaceae" / "Cymbidium ensifolium")
    lc = res["groups"][2]["candidates"][0]                          # not in the library
    assert lc["gallery_sim"] is None and lc["gallery_ref"] == ""
    assert lc["archive_target"].startswith(str(root))
    # the library's own photos are never treated as batch photos
    assert all(os.path.normcase(str(root)) not in os.path.normcase(p["path"]) for g in res["groups"] for p in g["photos"])


def _layer_bytes(model_id="fake-bioclip", dim=64, species=tuple(s for s, _c in PLANTS)):
    W = np.stack([name_vector(s, dim) for s in species])
    meta = {"format": "pbi-layer", "version": 1, "kind": "prototype", "model_id": model_id, "dim": dim,
            "n_species": len(species), "n_photos": 0, "alpha": 1.0, "threshold": 0.9, "weight": 3.0,
            "logit_scale": 100.0, "name": "测试层", "created": "2026-11-18T10:00:00", "app_version": "1.0",
            "note": ""}
    return LayerStore._pack(meta, W, list(species), [""] * len(species))


def test_learned_layer_is_used(make, folder):
    ctx = make()
    item = ctx.layers.import_bytes(_layer_bytes(), "t.pbilayer.npz")
    bid, _ = run(ctx, folder, layer_id=item["id"])
    res = results(ctx, bid)
    assert res["settings"]["layer_id"] == item["id"] and res["learn"] is True
    assert "图库学习" in res["sources"]
    for g, (sci, _c) in zip(res["groups"], PLANTS):
        top = g["candidates"][0]
        assert top["sci"] == sci and "图库学习" in g["sources"]
        assert top["evidence"]["图库学习"]["rank"] == 1 and top["evidence"]["图库学习"]["p"] >= 0.9


def test_layer_needs_the_similarity_its_model_asks_for(make, folder, monkeypatch):
    from florasort.fusion import GalleryParams
    ctx = make()
    monkeypatch.setattr(ctx.models, "gallery_params", lambda mid: GalleryParams(learned_min_sim=1.01), raising=False)
    item = ctx.layers.import_bytes(_layer_bytes(), "t.pbilayer.npz")
    bid, _ = run(ctx, folder, layer_id=item["id"])
    assert all("图库学习" not in g["sources"] for g in results(ctx, bid)["groups"])


def test_a_very_similar_library_photo_admits_the_layer_too(make, folder, tmp_path, monkeypatch):
    """The mean of a species' photos can be further away than the one that shows the same plant."""
    from florasort.fusion import GalleryParams
    ctx = make()
    _library(ctx, tmp_path)                                 # Ficus hirta, Cymbidium ensifolium
    item = ctx.layers.import_bytes(_layer_bytes(), "t.pbilayer.npz")
    for open_s0, answered in ((0.5, ["Ficus hirta", "Cymbidium ensifolium"]), (1.01, [])):
        monkeypatch.setattr(ctx.models, "gallery_params", lambda mid: GalleryParams(learned_min_sim=1.01, open_s0=open_s0), raising=False)
        bid, _ = run(ctx, folder, layer_id=item["id"], refresh=True)
        got = [tag_of(g["photos"][0]) for g in results(ctx, bid)["groups"] if "图库学习" in g["sources"]]
        assert got == answered
    # the layer calls it "Ficus simplicissima", the library has the photos under "Ficus hirta": one species
    monkeypatch.setattr(ctx.models, "gallery_params", lambda mid: GalleryParams(learned_min_sim=1.01, open_s0=0.5), raising=False)
    key = ctx.names.canonical_key
    monkeypatch.setattr(ctx.names, "canonical_key", lambda n: key("Ficus hirta" if n == "Ficus simplicissima" else n))
    W = _layer_bytes(species=("Ficus hirta",))
    with np.load(io.BytesIO(W)) as z:
        one = ctx.layers.import_bytes(LayerStore._pack(json.loads(str(z["meta"])), z["W"], ["Ficus simplicissima"], [""]), "o.pbilayer.npz")
    bid, _ = run(ctx, folder, layer_id=one["id"], refresh=True)
    assert "图库学习" in results(ctx, bid)["groups"][0]["sources"]


def test_names_that_are_encoded_do_not_count_as_groups(make, folder):
    """The stage 分组 showed "89/1" while the names of a new checklist were encoded."""
    class Counting(FakeEngine):
        def label_matrix(self, names, aliases=None, job=None):
            job.check()
            job.progress(inc=len(names))
            job.warn("CUDA 不可用，已改用 CPU")       # the model may have to be loaded again here
            return super().label_matrix(names, aliases)
    ctx = make(engine=Counting(cache_dir=None))
    item = ctx.checklists.import_bytes("\n".join(s for s, _c in PLANTS).encode(), "names.txt")
    _bid, info = run(ctx, folder, checklist_id=item["id"])
    group = next(s for s in info["stages"] if s["key"] == "group")
    assert (group["done"], group["total"]) == (1, 1) and "CUDA 不可用，已改用 CPU" in info["warnings"]


def test_layer_for_another_model_is_refused(make, folder):
    ctx = make()
    item = ctx.layers.import_bytes(_layer_bytes(model_id="bioclip-2"), "t.pbilayer.npz")
    bid, info = run(ctx, folder, state="error", layer_id=item["id"])
    assert info["error"]["code"] == "MODEL_MISMATCH" and "是为 BioCLIP 2 生成的，当前模型是 fake-bioclip，" in info["error"]["message"]


def test_preview_names_the_model_a_run_will_use(make, folder, monkeypatch):
    """The engine still has the one before loaded after another was made the current model."""
    ctx = make()
    monkeypatch.setattr(ctx.models, "active", lambda: "bioclip-1")
    assert ctx.engine.model_id == "fake-bioclip" and ctx.runner.preview(str(folder))["bioclip"]["model_id"] == "bioclip-1"


def test_failed_embeddings_drop_photos_with_warning(make, folder):
    bad = sorted(folder.glob("*@Ficus_hirta.jpg"))[0]
    ctx = make(engine=FakeEngine(cache_dir=None, fail=[bad.name]))
    bid, info = run(ctx, folder)
    assert any("无法计算图像特征" in w for w in info["warnings"])
    paths = [p["path"] for g in results(ctx, bid)["groups"] for p in g["photos"]]
    assert len(paths) == 11 and str(bad) not in paths


def test_cloud_only_photos_are_skipped(make, folder, monkeypatch):
    from florasort import pipeline
    cloud = sorted(folder.glob("*.jpg"))[-1]
    monkeypatch.setattr(pipeline, "is_cloud_only", lambda p: os.path.basename(str(p)) == cloud.name)
    ctx = make()
    bid, info = run(ctx, folder)
    assert any("云端" in w for w in info["warnings"])
    assert sum(len(g["photos"]) for g in results(ctx, bid)["groups"]) == 11


# -- preview and options ------------------------------------------------------------------------------
def test_preview(make, folder):
    ctx = make()
    pv = ctx.runner.preview(f'  "{folder}"  ')
    assert pv["exists"] is True and pv["batch_id"] == batch_id(folder)
    assert pv["photos"] == 12 and pv["new_photos"] == 12 and pv["heic"] == 0 and pv["no_exif"] == 0
    assert pv["est_groups"] == 4 and pv["plantnet"]["calls"] == 4 and pv["botclip"]["calls"] == 8 and pv["botclip"]["calls_existing"] == 0
    assert pv["date_range"] == ["2021-08-30 10:00:00", "2021-08-30 10:15:20"]
    assert pv["bioclip"] == {"available": True, "model_id": "fake-bioclip", "reason": ""}
    run(ctx, folder)
    pv = ctx.runner.preview(str(folder))
    assert pv["new_photos"] == 0 and pv["existing"] is True and not pv["warnings"]          # the page says it itself
    missing = ctx.runner.preview(str(folder.parent / "nope"))
    assert missing["exists"] is False and "文件夹不存在" in missing["warnings"]


def test_preview_warns_only_when_little_or_nothing_can_identify(make, folder):
    none = make(plantnet=FakePlantNet(configured=False), botai=FakeBotAI(configured=False), engine=None).runner.preview(str(folder))
    assert len(none["warnings"]) == 1 and "还没有可用的识别来源" in none["warnings"][0]
    bot = make(plantnet=FakePlantNet(configured=False), botai=FakeBotAI(), engine=None).runner.preview(str(folder))
    assert len(bot["warnings"]) == 1 and "只有 Bot.CLIP 可用：每天约 50 组" in bot["warnings"][0]
    assert not make(plantnet=FakePlantNet(configured=False), botai=FakeBotAI()).runner.preview(str(folder))["warnings"]
    off = make(plantnet=FakePlantNet(configured=False), botai=FakeBotAI(configured=False), engine=None)
    off.config.update({"bioclip": {"enabled": False}})                  # installed, but switched off
    assert "在“设置”里打开本地 BioCLIP" in off.runner.preview(str(folder))["warnings"][0]


def test_options_from_dict_and_validation(make):
    ctx = make()
    o = BatchOptions.from_dict({"grouping": {"gap_s": 30}, "retry": "plantnet"}, config=ctx.config)
    assert o.gap_s == 30 and o.level == "normal" and o.max_n == 30 and o.retry == ["plantnet"] and o.project == "k-china"
    o = BatchOptions.from_dict({}, settings={"project": "all", "botclip_mode": "uncertain", "model_id": None,
                                             "checklist_id": "yk", "grouping": {"level": "strict", "gap_s": 90}},
                               config=ctx.config)
    assert o.project == "all" and o.botclip_mode == "uncertain" and o.use_bioclip is False
    assert o.checklist_id == "yk" and o.gap_s == 90 and o.level == "strict"
    # a batch of an early test version stored the numbers of the old rule: they are not used
    o = BatchOptions.from_dict({}, settings={"grouping": {"gap_s": 60, "min_sim": 0.6, "max_n": 6}}, config=ctx.config)
    assert (o.level, o.gap_s, o.max_n) == ("normal", 300, 30)
    for bad in ({"botclip_mode": "sometimes"}, {"project": "k china"}, {"retry": ["bioclip"]},
                {"grouping": {"level": "medium"}}, {"grouping": {"max_n": "x"}}):
        with pytest.raises(PbiError) as ei:
            BatchOptions.from_dict(bad, config=ctx.config)
        assert ei.value.code == "BAD_INPUT"


def test_missing_folder_is_bad_input(make, tmp_path):
    ctx = make()
    with pytest.raises(PbiError) as ei:
        ctx.runner.start(str(tmp_path / "nope"), BatchOptions())
    assert ei.value.code == "BAD_INPUT"


def test_identifier_direct(make, folder, tmp_path):
    """Identifier.identify returns every group field except id and photos (SPEC 6.2)."""
    ctx = make()
    ctx.engine.ensure_loaded()
    paths = [str(p) for p in sorted(folder.glob("*@Ficus_hirta.jpg"))]
    from florasort import imaging
    fps = [imaging.fingerprint(p) for p in paths]
    emb, ok = ctx.engine.embed(paths, fps)
    ident = Identifier(ctx, str(folder), BatchOptions(), ctx.engine, None, None, None, tmp_path / "thumbs")
    try:
        out = ident.identify(paths, fps, emb)
    finally:
        ident.close()
    assert set(out) == GROUP_KEYS - {"id", "photos"} | {"plantnet_fps", "plantnet_project"}
    assert out["plantnet_fps"] == fps[:5] and out["plantnet_project"] == "k-china"
    assert out["candidates"][0]["sci"] == "Ficus hirta" and out["confidence"] == "高"
    json.dumps(out)                                                  # plain JSON types only


def test_big_group_sends_photos_from_start_to_end(make, tmp_path, home):
    """A plant with 9 photos is one group; Pl@ntNet gets 5 of them spread over it, not the first 5."""
    folder = tmp_path / "big"
    for i in range(9):
        make_jpeg(folder / f"P{i}@Ficus_hirta.jpg", (60, 150, 50), taken=f"2021:08:30 10:00:{i * 5:02d}", noise_seed=i)
    ctx = make(engine=FakeEngine(cache_dir=home / "cache", model_id="bioclip-2.5"))
    bid, _ = run(ctx, folder)
    [g] = results(ctx, bid)["groups"]
    fps = [p["fp"] for p in g["photos"]]
    assert len(fps) == 9 and g["plantnet_fps"] == [fps[i] for i in (0, 2, 4, 6, 8)]
    assert [sorted(c) for c in ctx.plantnet.calls] == [sorted(g["plantnet_fps"])]
    # an answer for other photos of the group (an older version sent the first 5) is used again
    res = results(ctx, bid)
    ctx.plantnet.identify([p["path"] for p in g["photos"][:5]], fps[:5], "k-china", nb_results=3)
    calls = len(ctx.plantnet.calls)
    for sent in (fps[:5], None):                    # in early test versions a group did not say which photos were sent
        res["groups"][0].pop("plantnet_fps", None)
        if sent:
            res["groups"][0]["plantnet_fps"] = sent
        ctx.batches.save_results(bid, res)
        run(ctx, folder, refresh=True)
        [g] = results(ctx, bid)["groups"]
        assert g["plantnet_fps"] == fps[:5] and g["status"]["plantnet"] == "done" and len(ctx.plantnet.calls) == calls


def test_photo_choice_when_photos_go_missing(make, tmp_path, home):
    ctx = make(engine=FakeEngine(cache_dir=home / "cache", model_id="bioclip-2.5"))
    paths = [str(make_jpeg(tmp_path / f"P{i}.jpg", noise_seed=i)) for i in range(9)]
    fps = [f"f{i}" for i in range(9)]
    ident = Identifier(ctx, str(tmp_path), BatchOptions(), ctx.engine, None, None, None, tmp_path / "thumbs")
    try:
        os.remove(paths[4])                         # removed in Explorer: it cannot be sent
        assert ident.pn_photos(paths, fps)[1] == ["f0", "f2", "f5", "f6", "f8"]
        first = ident.pn_photos(paths, fps)
        ident.prefetch_plantnet([first])
        # photo 3, not sent, is deleted while the request is under way: the same request still counts
        rest = [i for i in range(9) if i != 3]
        assert ident.pn_photos([paths[i] for i in rest], [fps[i] for i in rest]) == first
        # an answer for photos of which one is gone now is used while it is cached, else others are sent
        prev = {"plantnet_fps": fps[2:7], "status": {"plantnet": "done"}}
        ident._pn_key.clear()
        assert ident.pn_photos(paths, fps, prev)[1] == ["f0", "f2", "f5", "f6", "f8"]
        for known in (Future(), {"results": []}):              # under way, answered
            ident._pn[tuple(fps[2:7])] = known
            assert ident.pn_photos(paths, fps, prev)[1] == fps[2:7]
    finally:
        ident.close()


def test_photo_removed_after_its_request_was_queued(make, tmp_path):
    """The queued request cannot read it and fails: the group is asked about with the others."""
    ctx = make()
    paths = [str(make_jpeg(tmp_path / f"P{i}@Ficus_hirta.jpg", noise_seed=i)) for i in range(3)]
    fps = ["f0", "f1", "f2"]
    ident = Identifier(ctx, str(tmp_path), BatchOptions(use_bioclip=False), None, None, None, None, tmp_path / "thumbs")
    try:
        failed = Future()
        failed.set_exception(PbiError("读取照片失败"))
        ident._pn[tuple(fps)] = failed
        ident._pn_key.update(dict.fromkeys(fps, tuple(fps)))
        real, os_exists = ident.pn_photos, os.path.exists
        ident.pn_photos = lambda *a: (paths, fps) if os_exists(paths[1]) and not os.remove(paths[1]) else real(*a)
        out = ident.identify(paths, fps, None)
    finally:
        ident.close()
    assert out["status"]["plantnet"] == "done" and out["plantnet_fps"] == ["f0", "f2"]
    assert ctx.plantnet.calls == [("f0", "f2")]


def test_model_without_a_calibrated_rule_uses_the_old_one(make, folder):
    ctx = make()                                    # model_id "fake-bioclip"
    bid, _ = run(ctx, folder, max_n=2)
    res = results(ctx, bid)
    assert res["settings"]["grouping"]["similarity"] == "bioclip" and max(len(g["photos"]) for g in res["groups"]) == 2


def test_preview_counts_raw_files(make, folder):
    first = sorted(folder.glob("*.jpg"))[0]
    (folder / "RAW").mkdir()
    (folder / "RAW" / f"{first.stem}.ORF").write_bytes(b"raw")
    (folder / "ONLY_RAW.NEF").write_bytes(b"raw")
    make_jpeg(folder / f"{first.stem}.jpeg", noise_seed=99)      # two photos of one shot share the RAW
    pv = make().runner.preview(str(folder))
    assert pv["raw"] == 1 and any("1 个 RAW 文件没有同名的照片" in w for w in pv["warnings"])


def test_without_bioclip_later_runs_keep_its_groups(make, folder):
    ctx = make(plantnet=FakePlantNet(quota_left=2))
    bid, _ = run(ctx, folder)
    before = results(ctx, bid)["groups"]
    assert sum(g["status"]["plantnet"] == "pending" for g in before) == 2

    # the worker is broken now: retrying Pl@ntNet must not throw away the BioCLIP answers
    ctx2 = make(engine=FakeEngine(cache_dir=None, available=False))
    _bid, info = run(ctx2, folder, retry=["plantnet"])
    assert info["result"]["groups_refreshed"] == 0
    assert any("保持原样" in w for w in info["warnings"])
    after = results(ctx2, bid)
    assert after["groups"] == before

    photo_folder(folder.parent, [("Smilax china", (120, 40, 160))], start_minute=40, start_index=13)
    _bid, info = run(ctx2, folder)
    after = results(ctx2, bid)
    assert len(after["groups"]) == 5 and after["groups"][4]["status"]["bioclip"] == "off"
    assert after["sources"] == ["Pl@ntNet", "BioCLIP·全库"]               # earlier sources are kept
    assert after["settings"]["grouping"]["similarity"] == "color"


def test_without_plantnet_key_cached_answers_and_pending_marks_survive(make, folder):
    pn = FakePlantNet(quota_left=2)
    ctx = make(plantnet=pn)
    bid, _ = run(ctx, folder)
    before = {g["id"]: g for g in results(ctx, bid)["groups"]}
    pending = sorted(i for i, g in before.items() if g["status"]["plantnet"] == "pending")
    assert len(pending) == 2

    pn._configured = False                                         # the key was removed
    _bid, info = run(ctx, folder, retry=["plantnet"])
    assert info["result"]["groups_refreshed"] == 0 and any("无法补跑" in w for w in info["warnings"])

    calls = len(pn.calls)
    _bid, info = run(ctx, folder, refresh=True)                    # recompute: cached answers are reused
    assert info["result"]["groups_refreshed"] == 4 and len(pn.calls) == calls
    for g in results(ctx, bid)["groups"]:
        if g["id"] in pending:
            assert g["status"]["plantnet"] == "pending" and "Pl@ntNet" not in g["sources"]
        else:
            assert g["status"]["plantnet"] == "done" and g["sources"]["Pl@ntNet"] == before[g["id"]]["sources"]["Pl@ntNet"]
            assert g["confidence"] == "高"


def test_botclip_pending_survives_a_run_without_botai_key(make, folder):
    stems = [p.stem for p in folder.glob("*.jpg")]
    bot = FakeBotAI(limit=0)
    ctx = make(plantnet=FakePlantNet({s: [("Smilax china", 0.3)] for s in stems}), botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="uncertain")
    assert [g["status"]["botclip"] for g in results(ctx, bid)["groups"]] == ["pending"] * 4
    bot._configured = False
    _bid, info = run(ctx, folder, botclip_mode="uncertain", refresh=True)
    assert any("BotAI" in w for w in info["warnings"])
    assert [g["status"]["botclip"] for g in results(ctx, bid)["groups"]] == ["pending"] * 4


def test_group_moved_during_botclip_keeps_its_candidates(make, folder):
    """The review page works while a batch runs: a group confirmed meanwhile is not re-asked by
    Bot.CLIP (no quota spent, and its cand:N still points at the chosen species)."""
    bot = FakeBotAI()
    ctx = make(botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="off")
    bdir = ctx.batches.dir(bid)
    before = results(ctx, bid)["groups"]
    chosen = before[1]["candidates"][0]["sci"]
    real_clip = bot.clip_photo

    def clip_and_confirm(path, fp):
        if not bot.calls:                                 # while Bot.CLIP looks at group 1 …
            mover.apply_group(bdir, 2, {"choice": "cand:0", "sci": chosen}, resolver=ctx.names)
        return real_clip(path, fp)

    bot.clip_photo = clip_and_confirm
    run(ctx, folder, botclip_mode="all")
    after = {g["id"]: g for g in results(ctx, bid)["groups"]}
    assert len(bot.calls) == 6                            # groups 1, 3, 4 (two photos each)
    assert after[2]["candidates"] == before[1]["candidates"]
    assert (after[2].get("status") or {}).get("botclip") != "done"
    assert all(after[i]["status"]["botclip"] == "done" for i in (1, 3, 4))


class GbifResolver(FakeResolver):
    """prefetch like the real resolver: starts the given stage on the job, one name unanswered."""

    def __init__(self):
        super().__init__()
        self.prefetch_calls = []

    def prefetch(self, names, *, job=None, stage=None, **_kw):
        self.prefetch_calls.append((sorted(names), stage, job is not None))
        if job is not None and stage:
            job.stage(stage[0], stage[1], total=len(names))
            job.progress(done=len(names))
        return {"names": len(names), "queried": len(names), "failed": 1}


def test_checklist_gbif_prefetch_shows_on_the_identify_row(make, folder):
    """A checklist whose names GBIF has not answered yet: the batch asks with progress on the
    识别 row (no extra row; cancellable through the job) and warns about names left unanswered."""
    resolver = GbifResolver()
    ctx = make(checklists=FakeChecklists({"yk-0001": ("云开山", ["Ficus hirta", "Bidens pilosa"], {})}),
               names=resolver)
    _bid, info = run(ctx, folder, checklist_id="yk-0001")
    names, stage, with_job = resolver.prefetch_calls[0]
    assert names == ["Bidens pilosa", "Ficus hirta"] and stage[0] == "identify" and with_job
    assert [s["key"] for s in info["stages"]] == [k for k, _ in STAGES]
    assert next(s for s in info["stages"] if s["key"] == "identify")["label"] == "识别"
    assert sum("GBIF" in w and "1 个名字" in w for w in info["warnings"]) == 1


# =========================================================================================== LLM review
class FakeLlm:
    """sources.llm.LlmClient look-alike. answer(candidate names) -> species; fail: PbiError raised."""

    def __init__(self, answer=None, *, ok=True, reason="", fail=None):
        self.answer = answer or (lambda names: names[0])
        self.ok, self.reason, self.fail = ok, reason, fail
        self.workers = 2
        self.calls: list[list[str]] = []

    def __bool__(self):
        return True

    def state(self):
        return self.ok, self.reason

    def describe(self):
        return "Fake · test-model"

    def review(self, paths, fps, candidates):
        names = [c["sci"] for c in candidates]
        self.calls.append(names)
        if self.fail is not None:
            raise self.fail
        return {"species": self.answer(names), "cn": "", "confidence": 0.9, "reason": "测试理由",
                "provider": "fake", "model": "test-model", "usd": 0.01, "cached": False}


def all_low(monkeypatch):
    """The LLM reorders 低 groups only; the fake sources give 中 or 高."""
    monkeypatch.setattr("florasort.fusion.confidence", lambda *a, **k: ("低", False))


def test_llm_reorders_low_groups(make, folder, monkeypatch):
    """低 groups: the LLM's pick moves to the top, its per-source ranking follows, an answer outside
    the list is added at the end, and a second run asks nothing."""
    all_low(monkeypatch)

    def answer(names):
        if names[0] == "Ficus hirta":
            return names[1]                       # picks the 2nd candidate
        if names[0] == "Lantana camara":
            return "Litsea cubeba"                # a species outside the list
        return names[0]                           # agrees
    llm = FakeLlm(answer)
    ctx = make(llm=llm)
    bid, info = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    res = results(ctx, bid)
    assert res["settings"]["llm_mode"] == "uncertain" and len(llm.calls) == 4
    assert all(len(c) == 3 for c in llm.calls)
    assert any("LLM 复核了 4 / 4 组" in w and "1 组改了首选" in w for w in info["summary"])
    by_tag = {tag_of(g["photos"][0]): g for g in res["groups"]}
    fh = by_tag["Ficus hirta"]
    assert fh["status"]["llm"] == "done" and fh["confidence"] == "低"
    assert fh["llm"]["reordered"] and fh["llm"]["pick"] == 2 and not fh["llm"]["dissent"]
    assert fh["candidates"][1]["sci"] == "Ficus hirta" and fh["candidates"][0]["evidence"]["LLM"] == {"p": None, "rank": 1}
    pn = fh["sources"]["Pl@ntNet"]                 # still Pl@ntNet's own order, pointing at the new positions
    assert [fh["candidates"][ci]["sci"] for ci, _p in pn][0] == "Ficus hirta" and pn[0][1] == pytest.approx(0.62, abs=0.01)
    agree = by_tag["Cymbidium ensifolium"]
    assert agree["llm"]["agree"] and not agree["llm"]["reordered"] and agree["candidates"][0]["sci"] == "Cymbidium ensifolium"
    la = by_tag["Lantana camara"]
    assert la["llm"]["extra"] and la["llm"]["pick"] == 0 and la["candidates"][0]["sci"] == "Lantana camara"
    extra = la["candidates"][-1]
    assert extra["sci"] == "Litsea cubeba" and extra["llm_extra"] and extra["share"] == 0.0
    assert extra["target"].endswith("Litsea cubeba") and extra["evidence"] == {"LLM": {"p": None, "rank": 1}}
    # nothing new: no further LLM calls, the batch stays as it is
    _bid, info2 = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    assert len(llm.calls) == 4 and results(ctx, bid)["groups"] == res["groups"]
    # exported evidence lists the LLM pick without a score
    from florasort.export import export_groups_csv
    path = export_groups_csv(res, {}, ctx.paths.root / "out")
    assert "LLM#1" in Path(path).read_text(encoding="utf-8-sig")


def test_llm_names_a_hybrid_or_nothing_usable(make, folder):
    """"Bauhinia x blakeana" becomes a usable candidate, "Rubus sp." none at all; a species further
    down the list than what the LLM was shown is found there instead of being added again."""
    llm = FakeLlm(lambda names: {"Ficus hirta": "Bauhinia x blakeana", "Lantana camara": "Rubus sp."}.get(names[0], names[0]))
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    by_tag = {tag_of(g["photos"][0]): g for g in results(ctx, bid)["groups"]}
    assert by_tag["Ficus hirta"]["candidates"][-1]["sci"] == "Bauhinia blakeana"
    la = by_tag["Lantana camara"]
    assert not la["llm"]["extra"] and all(not c["sci"].startswith("Rubus") for c in la["candidates"])


def test_llm_choice_below_the_shown_candidates(make, folder, monkeypatch):
    all_low(monkeypatch)
    monkeypatch.setattr("florasort.pipeline.LLM_SHOWN", 2)
    seen = {}

    class Llm(FakeLlm):
        def review(self, paths, fps, candidates):
            return {**super().review(paths, fps, candidates), "species": seen[candidates[0]["sci"]]}
    llm = Llm()
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder, use_bioclip=False)                    # first without the LLM: see the lists
    for g in results(ctx, bid)["groups"]:
        seen[g["candidates"][0]["sci"]] = g["candidates"][2]["sci"]
    run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    for g in results(ctx, bid)["groups"]:
        names = [c["sci"] for c in g["candidates"]]
        assert g["llm"]["pick"] == 3 and g["llm"]["reordered"] and len(names) == len(set(names)) == 3


def test_llm_failures_are_reported_and_a_verdict_does_not_outlive_its_candidates(make, folder, monkeypatch):
    from florasort.errors import Upstream
    all_low(monkeypatch)
    llm = FakeLlm(lambda names: names[1])
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    assert all(g["llm"]["reordered"] for g in results(ctx, bid)["groups"])
    llm.fail = Upstream("无法连接 LLM 服务（检查网络或代理）", code="NETWORK")
    llm.workers = 1
    _bid, info = run(ctx, folder, use_bioclip=False, llm_mode="uncertain", refresh=True)
    res = results(ctx, bid)
    assert all("llm" not in g and g["status"]["llm"] == "pending" for g in res["groups"])
    assert any("无法连接" in w for w in info["warnings"]) and info["summary"] == []
    assert len(llm.calls) <= 4 + 4                                       # stops after three failures in a row


def test_llm_retry_and_moved_groups(make, folder):
    """补跑 takes every waiting group, also with the LLM switched off since; a group that was
    confirmed meanwhile no longer counts as waiting. A deleted photo does not fail its group."""
    llm = FakeLlm(ok=False, reason="没有 key")
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder, llm_mode="all")                         # 高 groups, waiting
    assert ctx.batches.summary(bid)["pending"]["llm"] == 4
    mover.apply_group(ctx.batches.dir(bid), 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=ctx.names)
    assert ctx.batches.summary(bid)["pending"]["llm"] == 3
    g2 = results(ctx, bid)["groups"][1]
    os.remove(g2["photos"][0]["path"])
    llm.ok = True
    _bid, info = run(ctx, folder, llm_mode="off", retry=["llm"])
    assert len(llm.calls) == 3 and info["result"]["pending"]["llm"] == 0
    assert ctx.batches.summary(bid)["pending"]["llm"] == 0


def test_llm_on_confident_groups_only_flags(make, folder):
    """BioCLIP + Pl@ntNet -> every group is 高: "uncertain" asks nothing; "all" never reorders,
    it flags the groups where the LLM chose another species."""
    llm = FakeLlm(lambda names: names[-1])
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder, llm_mode="uncertain")
    res = results(ctx, bid)
    assert llm.calls == [] and all(g["confidence"] == "高" and g["status"]["llm"] == "skipped" for g in res["groups"])
    tops = [g["candidates"][0]["sci"] for g in res["groups"]]
    _bid, info = run(ctx, folder, llm_mode="all")            # mode changed: the 高 groups are asked now
    res = results(ctx, bid)
    assert len(llm.calls) == 4 and [g["candidates"][0]["sci"] for g in res["groups"]] == tops
    for g in res["groups"]:
        assert g["llm"]["dissent"] and not g["llm"]["reordered"] and g["status"]["llm"] == "done"
        assert "LLM" not in g["candidates"][0]["evidence"]


def test_llm_on_medium_groups_only_flags(make, folder):
    """Pl@ntNet only -> every group is 中: asked in "uncertain" mode, but its choice stays a remark."""
    llm = FakeLlm(lambda names: "Litsea cubeba" if names[0] == "Lantana camara" else names[1])
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder, use_bioclip=False)
    tops = [g["candidates"][0]["sci"] for g in results(ctx, bid)["groups"]]
    _bid, info = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    res = results(ctx, bid)
    assert len(llm.calls) == 4 and [g["candidates"][0]["sci"] for g in res["groups"]] == tops
    assert all(g["confidence"] == "中" and g["llm"]["dissent"] and not g["llm"]["reordered"] for g in res["groups"])
    assert sorted(g["llm"]["pick"] for g in res["groups"]) == [0, 2, 2, 2]
    assert any("4 组有异议（未改顺序）" in w and "改了首选" not in w for w in info["summary"])


def test_llm_unavailable_or_out_of_quota_leaves_groups_pending(make, folder):
    from florasort.errors import QuotaExhausted
    llm = FakeLlm(ok=False, reason="没有找到 Antigravity CLI（agy.exe）")
    ctx = make(llm=llm)
    bid, info = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    res = results(ctx, bid)
    assert llm.calls == [] and res["pending"]["llm"] == [g["id"] for g in res["groups"]]
    assert any("agy" in w and "待补跑" in w for w in info["warnings"])
    assert all("agy" in g["errors"]["llm"] for g in res["groups"])
    llm.ok, llm.fail = True, QuotaExhausted("LLM 额度用完", code="LLM_QUOTA")
    _bid, info = run(ctx, folder, use_bioclip=False, llm_mode="uncertain", retry=["llm"])   # not idle: pending
    res = results(ctx, bid)
    assert 1 <= len(llm.calls) <= 4 and len(res["pending"]["llm"]) == 4
    assert any("额度" in w and "待补跑" in w for w in info["warnings"])
    llm.fail = None
    _bid, info = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    res = results(ctx, bid)
    assert res["pending"]["llm"] == [] and all(g["status"]["llm"] == "done" for g in res["groups"])


# ============================================================================ names, memory
def test_remote_traditional_names_are_simplified(make, folder, monkeypatch):
    """Pl@ntNet's common names are often Traditional; the user's own checklist names stay as written."""
    common = {"Ficus hirta": ["hairy fig", "裏白懸鉤子"], "Bidens pilosa": ["大花咸豐草", "鬼针草"],
              "Lantana camara": ["馬纓丹、 五色梅"], "Cymbidium ensifolium": ["建蘭"]}
    real = FakePlantNet.common_names
    monkeypatch.setattr(FakePlantNet, "common_names",
                        staticmethod(lambda res: {n: common.get(n, v) for n, v in real(res).items()}))
    lists = FakeChecklists({"c-1": ("名录", ["Cymbidium ensifolium"], {"Cymbidium ensifolium": "建蘭"})})
    ctx = make(checklists=lists)
    bid, _ = run(ctx, folder, checklist_id="c-1")
    tops = {g["candidates"][0]["sci"]: g["candidates"][0] for g in results(ctx, bid)["groups"]}
    assert tops["Ficus hirta"]["cn"] == "里白悬钩子" and tops["Ficus hirta"]["target"].endswith("Ficus hirta 里白悬钩子")
    assert tops["Bidens pilosa"]["cn"] == "鬼针草"            # one already in Simplified characters is preferred
    assert tops["Lantana camara"]["cn"] == "马缨丹"            # the first of several names
    assert tops["Cymbidium ensifolium"]["cn"] == "建蘭" and tops["Cymbidium ensifolium"]["cn_source"] == "checklist"


def test_mainland_name_replaces_a_converted_one(make, folder, monkeypatch):
    class Resolver(FakeResolver):
        def taxonclean_names(self, names):
            self.asked = names
            return {"Ficus hirta": "粗叶榕"}
    common = {"Ficus hirta": ["掌葉榕"], "Bidens pilosa": ["大花咸豐草"], "Lantana camara": ["马缨丹"]}
    monkeypatch.setattr(FakePlantNet, "common_names", staticmethod(lambda res: common))
    ctx = make(names=Resolver())
    bid, _ = run(ctx, folder, use_bioclip=False)
    tops = {g["candidates"][0]["sci"]: g["candidates"][0] for g in results(ctx, bid)["groups"]}
    assert set(ctx.names.asked) == {"Ficus hirta", "Bidens pilosa"}              # 马缨丹 was fine already
    assert (tops["Ficus hirta"]["cn"], tops["Ficus hirta"]["cn_source"]) == ("粗叶榕", "taxonclean")
    assert tops["Ficus hirta"]["target"].endswith("Ficus hirta 粗叶榕")
    assert tops["Bidens pilosa"]["cn"] == "大花咸丰草"                            # nothing better: converted


def test_first_candidates_get_their_chinese_names_first(make, folder, monkeypatch):
    """Remote lookups are limited per run: the top candidate of every group comes before any second one."""
    monkeypatch.setattr(FakePlantNet, "common_names", staticmethod(lambda res: {}))
    ctx = make()
    run(ctx, folder, use_bioclip=False)
    asked = ctx.names.remote_calls[0]
    assert set(asked[:4]) == {sci for sci, _c in PLANTS} and len(asked) > 4


def test_taxonclean_failure_is_reported(make, folder, monkeypatch):
    class Resolver(FakeResolver):
        taxonclean_error = ""

        def remote_cn(self, names, budget, **kw):
            self.taxonclean_error = "BotAI 拒绝了请求：处理文件数已达上限"
            return {}
    monkeypatch.setattr(FakePlantNet, "common_names", staticmethod(lambda res: {}))
    ctx = make(names=Resolver())
    _bid, info = run(ctx, folder, use_bioclip=False)
    assert any("TaxonClean" in w and "上限" in w for w in info["warnings"])


def test_bioclip_is_released_when_no_batch_needs_it(make, folder, tmp_path):
    """Its memory goes back before the LLM review / name lookups, not after ten idle minutes, but it
    stays loaded for a batch that is already queued."""
    seen = {}

    class Llm(FakeLlm):
        def review(self, paths, fps, candidates):
            seen["released"] = engine.releases
            return super().review(paths, fps, candidates)
    engine = FakeEngine(cache_dir=None, delay=0.05)
    ctx = make(engine=engine, llm=Llm())
    bid, _ = run(ctx, folder, llm_mode="all")
    assert engine.releases == 1 and seen["released"] == 1
    assert results(ctx, bid)["settings"]["model_id"] == "fake-bioclip"
    a = photo_folder(tmp_path / "a", name="day1", start_index=100)
    b = photo_folder(tmp_path / "b", name="day2", start_index=200)
    _b1, j1 = ctx.runner.start(str(a), BatchOptions())
    _b2, j2 = ctx.runner.start(str(b), BatchOptions())           # queued behind the first
    assert j1.wait(60) and j2.wait(60)
    assert engine.releases == 2                                    # once, after the last one
    ctx.config.update({"bioclip": {"unload_after_batch": False}})
    run(ctx, folder, refresh=True)
    assert engine.releases == 2


def test_missing_names_are_filled_by_a_later_run(make, folder, monkeypatch):
    """TaxonClean refused, the lookup limit reached or a cancel: running the batch again goes on."""
    monkeypatch.setattr(FakePlantNet, "common_names", staticmethod(lambda res: {}))
    ctx = make()
    bid, _ = run(ctx, folder, use_bioclip=False)
    assert not results(ctx, bid)["groups"][0]["candidates"][0]["cn"]
    write_decisions(ctx.batches.dir(bid), {"1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "", "target": ""}})
    ctx.names.remote = {"Ficus hirta": ("粗叶榕", "inat")}
    run(ctx, folder, use_bioclip=False)                                  # nothing new, nothing to redo
    c = results(ctx, bid)["groups"][0]["candidates"][0]
    assert c["cn"] == "粗叶榕" and c["target"].endswith("Ficus hirta 粗叶榕")
    d = read_decisions(ctx.batches.dir(bid))["1"]
    assert d["cn"] == "粗叶榕" and d["target"] == c["target"]           # the choice made before follows


def test_cancelled_refresh_goes_on_where_it_stopped(make, folder):
    lists = FakeChecklists({"c-1": ("名录", ["Ficus hirta", "Bidens pilosa"], {})})
    ctx = make(checklists=lists)
    bid, _ = run(ctx, folder)
    real, seen = Identifier.identify, []

    def identify(self, *a, **kw):
        seen.append(1)
        if len(seen) == 3:
            self.job._cancel.set()
        return real(self, *a, **kw)
    Identifier.identify = identify
    try:
        run(ctx, folder, state="cancelled", refresh=True, checklist_id="c-1")
        res = results(ctx, bid)
        left = res["refresh_left"]
        assert res["incomplete"] and 0 < len(left) < 4
        n = len(seen)
        run(ctx, folder, checklist_id="c-1")                              # 继续识别
    finally:
        Identifier.identify = real
    res = results(ctx, bid)
    assert len(seen) == n + len(left) and "refresh_left" not in res and not res["incomplete"]
    assert all(g["candidates"][0]["in_checklist"] is not None for g in res["groups"])


def test_layer_choice_survives_a_run_without_bioclip(make, folder):
    ctx = make(engine=FakeEngine(cache_dir=None, load_error=PbiError("显存不够", code="CUDA_OOM")))
    bid, _ = run(ctx, folder, layer_id="my-layer")
    res = results(ctx, bid)
    assert res["settings"]["layer_id"] == "my-layer" and res["learn"] is False


def test_botclip_retry_with_the_mode_switched_off(make, folder):
    """Only the groups that wait are asked, and the batch keeps its mode."""
    bot = FakeBotAI(limit=2)
    ctx = make(plantnet=FakePlantNet({p.stem: [("Smilax china", 0.3)] for p in folder.glob("*.jpg")}), botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="uncertain")
    res = results(ctx, bid)
    assert res["pending"]["botclip"] == [2, 3, 4]
    res["groups"][1]["status"]["botclip"] = "skipped"
    ctx.batches.save_results(bid, res)
    bot.refill()
    run(ctx, folder, retry=["botclip"])
    res = results(ctx, bid)
    assert [g["status"]["botclip"] for g in res["groups"]] == ["done", "skipped", "done", "done"]
    assert res["settings"]["botclip_mode"] == "off"
    run(ctx, folder)
    assert "Bot.CLIP" in results(ctx, bid)["groups"][0]["sources"]


def test_llm_review_alone_does_not_load_bioclip(make, folder):
    engine, llm = FakeEngine(cache_dir=None), FakeLlm(lambda names: names[0])
    ctx = make(engine=engine, llm=llm)
    bid, _ = run(ctx, folder)
    loads, before = engine.loads, results(ctx, bid)
    run(ctx, folder, llm_mode="all")
    res = results(ctx, bid)
    assert engine.loads == loads and len(llm.calls) == 4 and all(g["status"]["llm"] == "done" for g in res["groups"])
    assert res["settings"] == {**before["settings"], "llm_mode": "all"} and res["sources"] == before["sources"]


def test_cancelling_the_llm_review_starts_no_further_group(make, folder):
    """The queue is emptied before the running calls are stopped: a freed thread must not pick up the
    next group (2 workers, 4 groups)."""
    import threading
    release, state = threading.Event(), {}

    class Llm(FakeLlm):
        def review(self, paths, fps, candidates):
            self.calls.append([c["sci"] for c in candidates])
            if len(self.calls) == 2:
                state["job"]._cancel.set()
            release.wait(20)
            raise PbiError("LLM 复核已取消", code="CANCELLED")

        def cancel(self):
            state["at_cancel"] = len(self.calls)
            release.set()
    llm = Llm()
    ctx = make(llm=llm)
    bid, job = ctx.runner.start(str(folder), BatchOptions(use_bioclip=False, llm_mode="uncertain"))
    state["job"] = job
    assert job.wait(30) and job.state == "cancelled"
    time.sleep(0.3)
    assert state["at_cancel"] == 2 and len(llm.calls) == 2
    assert results(ctx, bid)["incomplete"] and len(results(ctx, bid)["groups"]) == 4      # nothing lost


def test_llm_that_cannot_name_a_species_changes_nothing(make, folder):
    ctx = make(llm=FakeLlm(lambda names: ""))
    bid, _ = run(ctx, folder)
    before = results(ctx, bid)
    _, job = run(ctx, folder, llm_mode="all")
    res = results(ctx, bid)
    for old, new in zip(before["groups"], res["groups"]):
        assert new["candidates"] == old["candidates"] and new["confidence"] == old["confidence"]
        assert new["status"]["llm"] == "done" and not new["errors"].get("llm")
        assert new["llm"]["none"] and not new["llm"]["dissent"] and new["llm"]["reason"] == "测试理由"
    assert any("4 组未能识别" in w for w in job["summary"])
    run(ctx, folder, llm_mode="all")
    assert len(ctx.llm.calls) == 4                                        # answered: not asked again


def test_both_quotas_used_up_the_run_goes_on_and_is_completed_later(make, folder):
    """What the user sees: a notice during the run, groups that can be reviewed, one retry the next day."""
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI(limit=0)
    ctx = make(plantnet=pn, botai=bot, llm=FakeLlm(lambda names: names[0]))
    seen, real = [], ctx.llm.review
    ctx.llm.review = lambda *a, **k: seen.append(ctx.jobs.list(active_only=True)[0].notice) or real(*a, **k)
    bid, info = run(ctx, folder, botclip_mode="fallback", llm_mode="all")
    assert "Pl@ntNet、Bot.CLIP 今日额度已用完，继续用 BioCLIP、LLM 识别" in seen[0]
    assert "4 组先用 BioCLIP、LLM 识别" in info["notice"] and "补跑" in info["notice"]
    s = ctx.batches.summary(bid)
    assert s["pending"] == {"plantnet": 4, "baidu": 0, "botclip": 4, "llm": 0} and s["pending_groups"] == 4
    assert all(g["candidates"] and g["status"]["llm"] == "done" for g in results(ctx, bid)["groups"])
    pn.refill()
    llm = len(ctx.llm.calls)
    _b, info = run(ctx, folder, botclip_mode="fallback", llm_mode="all", retry=["plantnet", "botclip"])      # Bot.CLIP still has none
    s = ctx.batches.summary(bid)
    assert s["pending_groups"] == 0 and s["pending"] == {"plantnet": 0, "baidu": 0, "botclip": 0, "llm": 0} and not info["notice"]
    assert len(ctx.llm.calls) == llm and all(g["status"]["plantnet"] == "done" for g in results(ctx, bid)["groups"])


def notices(ctx):
    """Every notice a run gives, in order (the last one stays)."""
    from florasort.jobs import Job
    seen, real = [], Job.note
    Job.note = lambda self, msg: (seen.append(msg), real(self, msg))[1]
    return seen, lambda: setattr(Job, "note", real)


def test_notice_names_only_what_is_used(make, folder):
    ctx = make(plantnet=FakePlantNet(quota_left=0), botai=FakeBotAI(limit=0), llm=FakeLlm(fail=QuotaExhausted("LLM 额度用完", code="LLM_QUOTA")))
    seen, back = notices(ctx)
    try:
        _bid, info = run(ctx, folder, botclip_mode="fallback", llm_mode="all")
        assert "继续用 BioCLIP 识别" in seen[-2] and "LLM" not in seen[-2]          # the LLM stopped too
        assert "4 组先用 BioCLIP 识别" in info["notice"]
        # Bot.CLIP alone is used up, Pl@ntNet answers
        ctx2 = make(plantnet=FakePlantNet(), botai=FakeBotAI(limit=0), engine=None)
        seen.clear()
        _bid, info = run(ctx2, folder, botclip_mode="all", refresh=True, use_bioclip=False)
        assert any("Bot.CLIP 今日额度已用完，继续用 Pl@ntNet 识别" in x for x in seen) and "4 组先用 Pl@ntNet 识别" in info["notice"]
    finally:
        back()


def test_notice_when_the_quota_is_too_small_for_the_batch(make, folder):
    pn = FakePlantNet(quota_left=2)
    ctx = make(plantnet=pn)
    ctx.quota.plantnet_reported(2)
    seen, back = notices(ctx)
    try:
        _bid, info = run(ctx, folder)
    finally:
        back()
    assert any("Pl@ntNet 今日额度不够全部组使用，继续用 BioCLIP 识别" in x for x in seen)
    assert "2 组先用 BioCLIP 识别" in info["notice"]


def test_no_notice_after_a_cancelled_run(make, folder):
    ctx = make(plantnet=FakePlantNet(quota_left=0), llm=FakeLlm())
    real = ctx.llm.review

    def review(*a, **k):
        ctx.jobs.cancel(ctx.jobs.list(active_only=True)[0].id)
        return real(*a, **k)
    ctx.llm.review = review
    _bid, info = run(ctx, folder, state="cancelled", llm_mode="all")
    assert info["notice"] == ""


def test_one_retry_asks_every_source_that_was_waited_for(make, folder):
    """A later run was made with the LLM, Bot.CLIP and even Pl@ntNet off: the groups still get what they wait for."""
    pn, bot, llm = FakePlantNet(quota_left=0), FakeBotAI(limit=0), FakeLlm(fail=QuotaExhausted("LLM 额度用完", code="LLM_QUOTA"))
    ctx = make(plantnet=pn, botai=bot, llm=llm)
    bid, _ = run(ctx, folder, botclip_mode="fallback", llm_mode="all")
    assert ctx.batches.summary(bid)["pending_by"] == {"plantnet,botclip,llm": 4}
    run(ctx, folder, project="none", botclip_mode="off", llm_mode="off")
    pn.refill()
    bot.refill()
    llm.fail = None
    llm.calls.clear()
    bot.calls.clear()
    run(ctx, folder, project="none", botclip_mode="off", llm_mode="off", retry=["plantnet", "botclip", "llm"])
    s = ctx.batches.summary(bid)
    assert s["pending_groups"] == 0 and s["pending_by"] == {} and s["settings"]["project"] == "k-china"
    assert len(llm.calls) == 4 and not bot.calls               # Pl@ntNet has answered: no stand-in is needed
    assert all(g["status"]["plantnet"] == "done" and g["status"]["llm"] == "done" for g in results(ctx, bid)["groups"])


def test_llm_answer_is_kept_when_plantnet_is_asked_later(make, folder):
    """Pl@ntNet's quota was used up: the groups are reviewed with what there is. Asking Pl@ntNet later
    must not cost the LLM's quota a second time."""
    pn = FakePlantNet(quota_left=1)
    ctx = make(plantnet=pn, llm=FakeLlm(lambda names: names[-1] if names else "Ficus hirta"))
    bid, info = run(ctx, folder, llm_mode="all")
    assert any("额度用完" in w and "恢复" in w and "不会重复用 LLM" in w for w in info["warnings"])
    assert "Pl@ntNet 今日额度已用完。3 组先用 BioCLIP、LLM 识别" in info["notice"]
    before = {g["id"]: g for g in results(ctx, bid)["groups"]}
    asked = len(ctx.llm.calls)
    assert asked == 4 and sum(g["status"]["plantnet"] == "pending" for g in before.values()) == 3
    pn.refill()
    _b, info = run(ctx, folder, llm_mode="all", retry=["plantnet"])
    after = results(ctx, bid)["groups"]
    assert info["result"]["groups_refreshed"] == 3 and len(ctx.llm.calls) == asked
    for g in after:
        assert g["status"] == {**g["status"], "plantnet": "done", "llm": "done"}
        assert g["llm"]["species"] == before[g["id"]]["llm"]["species"] and "Pl@ntNet" in g["sources"]
        named = next(c for c in g["candidates"] if c["sci"] == g["llm"]["species"])
        assert named["evidence"]["LLM"] == {"p": None, "rank": 1}            # marked in the new list, too
        assert [len([c for c in g["candidates"] if "LLM" in c["evidence"]])] == [1]
    run(ctx, folder, llm_mode="all", refresh=True)                           # asked for on purpose: anew
    assert len(ctx.llm.calls) > asked


def test_scarce_plantnet_calls_go_to_the_least_certain_groups(make, folder, monkeypatch):
    ctx = make(plantnet=FakePlantNet(), engine=FakeEngine(model_id="bioclip-2"))
    ctx.quota.plantnet_reported(2)
    need = {1: 0.1, 2: 2.0, 3: 0.2, 4: 1.0}
    order = iter(need.values())
    monkeypatch.setattr(Identifier, "unsure", lambda self, fps, emb: next(order))
    bid, info = run(ctx, folder)
    st = {g["id"]: g["status"]["plantnet"] for g in results(ctx, bid)["groups"]}
    assert st == {1: "pending", 2: "done", 3: "pending", 4: "done"} and len(ctx.plantnet.calls) == 2
    assert any("只剩 2 次" in w for w in info["warnings"]) and any("2 组待补跑" in w for w in info["warnings"])
    # the counter is behind (another program, a new day): everything is asked when it is enough
    ctx.quota.plantnet_reported(400)
    _b, info = run(ctx, folder, retry=["plantnet"])
    assert info["result"]["pending"]["plantnet"] == 0 and len(ctx.plantnet.calls) == 4


def test_unsure_ranks_groups_by_what_bioclip_says(make, folder, tmp_path):
    ctx = make(engine=FakeEngine(model_id="bioclip-2"))
    ctx.engine.ensure_loaded()
    paths = [str(p) for p in sorted(folder.glob("*@Ficus_hirta.jpg"))]
    ident = Identifier(ctx, str(folder), BatchOptions(), ctx.engine, None, None, None, tmp_path / "thumbs")
    try:
        emb, _ok = ctx.engine.embed(paths, paths)
        sure = ident.unsure(paths, emb)
        assert 0 <= sure < 3 and ident.unsure(["x"], None) == 3.0
        calls = []
        real = ctx.engine.rank_tol
        ctx.engine.rank_tol = lambda *a, **k: calls.append(1) or real(*a, **k)
        assert ident.identify(paths, paths, emb)["sources"]["BioCLIP·全库"] and not calls        # not worked out twice
    finally:
        ident.close()


def test_llm_names_the_species_when_nothing_else_can(make, folder):
    """No BioCLIP and Pl@ntNet's quota used up: no candidates at all."""
    ctx = make(plantnet=FakePlantNet(quota_left=0), llm=FakeLlm(lambda names: "Ficus hirta" if not names else names[0]))
    bid, _ = run(ctx, folder, use_bioclip=False, llm_mode="uncertain")
    for g in results(ctx, bid)["groups"]:
        assert [c["sci"] for c in g["candidates"]] == ["Ficus hirta"] and g["confidence"] == "低" and g["llm"]["extra"]
        assert g["status"]["plantnet"] == "pending"


def test_llm_that_sees_an_animal_adds_no_candidate(make, folder):
    ctx = make(llm=FakeLlm(lambda names: "Canis familiaris"))
    real = ctx.llm.review
    ctx.llm.review = lambda *a, **k: {**real(*a, **k), "cn": "家犬", "reason": "照片主体是狗，并非植物"}
    bid, _ = run(ctx, folder, llm_mode="all")
    for g in results(ctx, bid)["groups"]:
        assert g["llm"]["no_plant"] and g["llm"]["none"] and g["llm"]["species"] == "Canis familiaris"
        assert "Canis familiaris" not in [c["sci"] for c in g["candidates"]]


# -- photos taken out of their group ("不是这株") ---------------------------------------------------------------
def test_set_aside_photos_become_groups_of_their_own(make, folder):
    ctx = make(engine=FakeEngine(model_id="bioclip-2.5"))
    bid, _ = run(ctx, folder)
    d, before = ctx.batches.dir(bid), results(ctx, bid)["groups"]
    a, b = [p["path"] for p in before[0]["photos"]], [p["path"] for p in before[1]["photos"]]
    for gid, p in ((1, a[0]), (2, b[0]), (2, b[1])):
        mover.aside_photo(d, gid, p)
    # an ordinary run neither lists them as new photos nor touches them
    _b, info = run(ctx, folder)
    assert info["result"]["groups_added"] == 0 and ctx.runner.preview(str(folder))["new_photos"] == 0
    make_jpeg(folder / "NEW@Ficus_hirta.jpg", taken="2021:08:30 18:00:00", noise_seed=77)
    calls = len(ctx.plantnet.calls)
    _b, info = run(ctx, folder, aside=[a[0], b[0], b[1], "C:\\nowhere.jpg"])
    new = results(ctx, bid)["groups"][len(before):]
    assert info["result"]["groups_added"] == len(new) == 2 and len(ctx.plantnet.calls) == calls + 2      # not the new file
    assert [[p["path"] for p in g["photos"]] for g in new] == [[a[0]], [b[0], b[1]]]
    assert all(g["candidates"] and g["photos"][0]["thumb"] for g in new)
    dec = read_decisions(d)
    assert batches.aside_photos(results(ctx, bid)["groups"], dec) == []
    assert [len(batches.members(g, dec.get(str(g["id"])))) for g in results(ctx, bid)["groups"]][:2] == [len(a) - 1, len(b) - 2]
    assert ctx.runner.preview(str(folder))["new_photos"] == 1
    # taken out of the new group: it comes from there now
    mover.aside_photo(d, new[0]["id"], a[0])
    assert [p["gid"] for p in batches.aside_photos(results(ctx, bid)["groups"], read_decisions(d))] == [new[0]["id"]]


def test_chosen_photos_as_one_group(make, folder):
    ctx = make()
    bid, _ = run(ctx, folder)
    d, groups = ctx.batches.dir(bid), results(ctx, bid)["groups"]
    picked = [groups[2]["photos"][0]["path"], groups[0]["photos"][0]["path"]]
    for gid, p in ((3, picked[0]), (1, picked[1])):
        mover.aside_photo(d, gid, p)
    run(ctx, folder, aside=picked, aside_one=True)
    assert [p["path"] for p in results(ctx, bid)["groups"][-1]["photos"]] == picked[::-1]            # by time


def test_groups_with_other_photos_are_recomputed_on_request(make, folder):
    ctx = make(llm=FakeLlm(lambda names: names[0]))
    bid, _ = run(ctx, folder, llm_mode="all")
    d, before = ctx.batches.dir(bid), results(ctx, bid)["groups"]
    out = before[0]["photos"][0]
    mover.aside_photo(d, 1, out["path"])
    mover.assign_photo(d, 2, out["path"])
    pn, llm = len(ctx.plantnet.calls), len(ctx.llm.calls)
    _b, info = run(ctx, folder, llm_mode="all", aside=[], changed=True)
    after = results(ctx, bid)["groups"]
    assert info["result"]["groups_refreshed"] == 2 and info["result"]["groups_added"] == 0
    assert len(ctx.plantnet.calls) == pn + 2 and len(ctx.llm.calls) == llm + 2        # other photos: asked anew
    assert out["fp"] not in after[0]["used"] and out["fp"] in after[1]["used"] and after[2:] == before[2:]
    dec = read_decisions(d)
    assert not any(batches.photos_changed(g, dec.get(str(g["id"])), set()) for g in after)
    _b, info = run(ctx, folder, llm_mode="all", aside=[], changed=True)
    assert info["result"]["groups_refreshed"] == 0


def test_answer_made_with_a_photo_of_another_plant_is_asked_again(make, folder):
    """The photo that was taken out was among those sent. Without quota the group waits for Pl@ntNet
    instead of keeping an answer about the other plant; a photo that is only deleted spoils nothing."""
    pn = FakePlantNet()
    ctx = make(plantnet=pn, llm=FakeLlm(lambda names: names[0]))
    bid, _ = run(ctx, folder, llm_mode="all")
    d, g = ctx.batches.dir(bid), results(ctx, bid)["groups"][0]
    mover.aside_photo(d, 1, g["photos"][0]["path"])
    pn.quota_left = 0
    _b, info = run(ctx, folder, llm_mode="all", aside=[], changed=True)
    g = results(ctx, bid)["groups"][0]
    assert g["status"]["plantnet"] == "pending" and "Pl@ntNet" not in g["sources"] and info["result"]["pending"]["plantnet"] == 1
    assert any("1 组待补跑" in w for w in info["warnings"])
    llm = len(ctx.llm.calls)
    pn.refill()
    run(ctx, folder, llm_mode="all", retry=["plantnet"])
    g = results(ctx, bid)["groups"][0]
    assert g["status"]["plantnet"] == "done" and set(g["plantnet_fps"]) == set(g["used"]) and len(ctx.llm.calls) == llm


def test_deleting_photos_does_not_make_groups_changed(make, folder, monkeypatch):
    ctx = make()
    bid, _ = run(ctx, folder)
    _delete(ctx, bid, monkeypatch, 2, 1)
    d, calls = ctx.batches.dir(bid), len(ctx.plantnet.calls)
    mover.aside_photo(d, 1, results(ctx, bid)["groups"][0]["photos"][0]["path"])
    _b, info = run(ctx, folder, aside=[], changed=True)
    assert info["result"]["groups_refreshed"] == 1 and len(ctx.plantnet.calls) == calls + 1


def test_group_recomputed_without_quota_is_not_changed_any_more(make, folder, monkeypatch):
    pn = FakePlantNet()
    ctx = make(plantnet=pn)
    bid, _ = run(ctx, folder)
    d, groups = ctx.batches.dir(bid), results(ctx, bid)["groups"]
    x = groups[0]["photos"][0]["path"]
    mover.aside_photo(d, 1, x)
    pn.quota_left = 0

    def changed():
        gs, dec = results(ctx, bid)["groups"], read_decisions(d)
        return [g["id"] for g in gs if batches.photos_changed(g, dec.get(str(g["id"])), batches.deleted_fps(gs, dec))]
    assert changed() == [1]
    run(ctx, folder, aside=[], changed=True)
    assert changed() == [] and "plantnet_fps" not in results(ctx, bid)["groups"][0]
    pn.refill()
    # put into another group, recomputed there, then deleted: the deletion is booked in group 1
    mover.assign_photo(d, 2, x)
    run(ctx, folder, aside=[], changed=True, retry=["plantnet"])
    assert changed() == []
    monkeypatch.setattr(mover.trash, "can_recycle", lambda p: True)
    monkeypatch.setattr(mover.trash, "recycle", os.remove)
    mover.delete_photo(d, 2, x)
    assert changed() == []


def test_a_run_of_set_aside_photos_leaves_an_unfinished_batch_unfinished(make, folder):
    ctx = make()
    bid, _ = run(ctx, folder)
    res = results(ctx, bid)
    ctx.batches.save_results(bid, {**res, "incomplete": True, "refresh_left": [2, 3, 4]})
    d, calls = ctx.batches.dir(bid), len(ctx.plantnet.calls)
    p = res["groups"][0]["photos"][0]["path"]
    mover.aside_photo(d, 1, p)
    _b, info = run(ctx, folder, aside=[p])
    after = results(ctx, bid)
    assert info["result"]["added_ids"] == [5] and info["result"]["groups_refreshed"] == 0 and len(ctx.plantnet.calls) == calls + 1
    assert after["incomplete"] is True and after["refresh_left"] == [2, 3, 4]
    _b, info = run(ctx, folder)                             # continuing the batch does the rest
    assert info["result"]["groups_refreshed"] == 3 and results(ctx, bid)["incomplete"] is False


@pytest.mark.parametrize("save_every", [1, 10])
def test_photos_of_a_run_are_reserved_until_their_group_is_saved(make, folder, monkeypatch, save_every):
    monkeypatch.setattr("florasort.pipeline.SAVE_EVERY", save_every)
    ctx = make()
    bid, _ = run(ctx, folder)
    d = ctx.batches.dir(bid)
    p, q = (results(ctx, bid)["groups"][i]["photos"][0]["path"] for i in (0, 1))
    mover.aside_photo(d, 1, p)
    mover.aside_photo(d, 2, q)
    seen, real = [], Identifier.identify

    def identify(self, *a, **k):
        for do in (lambda: mover.assign_photo(d, 3, p), lambda: mover.delete_photo(d, 1, p)):
            try:
                do()
            except PbiError as exc:
                seen.append(exc.message)
        mover.assign_photo(d, 3, q)                         # not part of this run
        return real(self, *a, **k)
    monkeypatch.setattr(Identifier, "identify", identify)
    run(ctx, folder, aside=[p])
    assert len(seen) == 2 and all("正在重新识别" in m for m in seen)
    dec, groups = read_decisions(d), results(ctx, bid)["groups"]
    where = [g["id"] for g in groups for x in batches.members(g, dec.get(str(g["id"]))) if x["path"] in (p, q)]
    assert where == [3, 5]
    mover.aside_photo(d, 5, p)                              # free again
    mover.assign_photo(d, 1, p)


def test_an_intermediate_save_keeps_the_later_photos_reserved(make, folder, monkeypatch):
    """A set-aside photo is still listed by the group it was taken from: that does not free it."""
    monkeypatch.setattr("florasort.pipeline.SAVE_EVERY", 1)
    ctx = make()
    bid, _ = run(ctx, folder)
    d, groups = ctx.batches.dir(bid), results(ctx, bid)["groups"]
    picked = [groups[0]["photos"][0]["path"], groups[2]["photos"][0]["path"]]
    for gid, p in zip((1, 3), picked):
        mover.aside_photo(d, gid, p)
    tried, real = [], Identifier.identify

    def identify(self, paths, *a, **k):
        out = real(self, paths, *a, **k)
        try:
            mover.assign_photo(d, 2, picked[1])
            tried.append("assigned")
        except PbiError as exc:
            tried.append(exc.message[:6])
        return out
    monkeypatch.setattr(Identifier, "identify", identify)
    _b, info = run(ctx, folder, aside=picked)
    assert info["result"]["added_ids"] == [5, 6] and tried == ["正在重新识别"] * 2
    mover.aside_photo(d, 6, picked[1])                      # the run is over
    mover.assign_photo(d, 2, picked[1])


def _delete(ctx, bid, monkeypatch, gid, n):
    """Delete the first n photos of a group as the review page does, without the real Recycle Bin."""
    monkeypatch.setattr(mover.trash, "can_recycle", lambda p: True)
    monkeypatch.setattr(mover.trash, "recycle", os.remove)
    paths = [p["path"] for p in next(g for g in results(ctx, bid)["groups"] if g["id"] == gid)["photos"]]
    for p in paths[:n]:
        mover.delete_photo(ctx.batches.dir(bid), gid, p)
    return paths


def test_later_runs_leave_deleted_photos_out(make, folder, monkeypatch):
    pn = FakePlantNet()
    ctx = make(plantnet=pn)
    bid, _ = run(ctx, folder)
    _delete(ctx, bid, monkeypatch, 1, 3)                            # the whole group
    second = _delete(ctx, bid, monkeypatch, 2, 1)
    before, n = results(ctx, bid)["groups"], len(pn.calls)
    _b, info = run(ctx, folder, refresh=True)
    assert info["result"]["groups_refreshed"] == 3 and info["result"]["groups_added"] == 0
    fps = {p["path"]: p["fp"] for p in before[1]["photos"]}
    assert [set(c) for c in pn.calls[n:]] == [{fps[p] for p in second[1:]}]      # the others: cached answers
    after = results(ctx, bid)["groups"]
    assert after[0] == before[0] and len(after[1]["photos"]) == 3   # the record keeps every photo
    # another photo that gets the name of a deleted one is a new photo
    make_jpeg(Path(second[0]), (10, 20, 200), taken="2021:08:30 15:00:00", noise_seed=99)
    _b, info = run(ctx, folder)
    assert info["result"]["groups_added"] == 1
    assert results(ctx, bid)["groups"][-1]["photos"][0]["path"] == second[0]
    assert read_decisions(ctx.batches.dir(bid))["2"]["deleted"] == [second[0]]


def test_photos_deleted_during_the_llm_review(make, folder, monkeypatch):
    """The page works live: the LLM gets what is left when a group's turn comes."""
    seen = {}

    class Llm(FakeLlm):
        def review(self, paths, fps, candidates):
            if not seen:
                _delete(ctx, bid, monkeypatch, 2, 1)
                _delete(ctx, bid, monkeypatch, 3, 3)
            seen[len(seen)] = [os.path.basename(p) for p in paths]
            return super().review(paths, fps, candidates)

    llm = Llm()
    llm.workers = 1
    ctx = make(llm=llm)
    bid, _ = run(ctx, folder)
    run(ctx, folder, llm_mode="all")
    assert [len(v) for v in seen.values() if v] == [3, 2, 3]
    g3 = results(ctx, bid)["groups"][2]
    assert "llm" not in g3


def test_plantnet_answer_survives_a_deleted_photo(make, folder, monkeypatch):
    pn, bot = _uncertain_plantnet(folder), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder)
    calls = len(pn.calls)
    for n in (1, 2):
        _delete(ctx, bid, monkeypatch, 3, n)
        run(ctx, folder, botclip_mode="uncertain")
        res = results(ctx, bid)
        g3 = res["groups"][2]
        assert g3["status"]["plantnet"] == "done" and g3["sources"]["Pl@ntNet"] and len(pn.calls) == calls
        g3["status"]["botclip"] = "pending"                         # once more, with another photo less
        ctx.batches.save_results(bid, res)
    assert len(bot.calls) == 2                                       # the second time from the cache


def test_bot_answers_are_kept_after_a_deletion_with_the_quota_used_up(make, folder, monkeypatch):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI(limit=8)
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="fallback")
    assert len(bot.calls) == 8
    _delete(ctx, bid, monkeypatch, 1, 1)
    pn.refill()
    _bid, info = run(ctx, folder, botclip_mode="fallback", retry=["plantnet"])
    groups = results(ctx, bid)["groups"]
    assert len(bot.calls) == 8 and info["result"]["pending"]["botclip"] == 0
    assert all(g["status"]["botclip"] == "done" and "Bot.CLIP" in g["sources"] for g in groups)


def test_fallback_leaves_groups_to_plantnet_once_it_is_back(make, folder):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI(limit=0)
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder, botclip_mode="fallback")
    assert results(ctx, bid)["pending"]["botclip"] == [1, 2, 3, 4]
    pn.refill()
    bot.refill(100)
    photo_folder(folder.parent, [("Smilax china", (120, 40, 160))], start_minute=40, start_index=13)
    run(ctx, folder, botclip_mode="fallback")                        # the next day: only a new plant
    assert len(bot.calls) == 0 and results(ctx, bid)["pending"]["plantnet"] == [1, 2, 3, 4]
    run(ctx, folder, botclip_mode="fallback", retry=["plantnet"])
    assert results(ctx, bid)["pending"] == {"plantnet": [], "baidu": [], "botclip": [], "llm": []} and len(bot.calls) == 0


def test_deleted_photos_names_and_copies(make, folder, monkeypatch):
    import shutil
    ctx = make()
    first = sorted(folder.glob("*.jpg"))[0]
    copy = folder / ("AAA" + first.name)                            # sorts first: the original is the duplicate
    shutil.copy2(first, copy)
    bid, _ = run(ctx, folder)
    listed = [p["path"] for g in results(ctx, bid)["groups"] for p in g["photos"]]
    assert str(copy) in listed and str(first) not in listed
    gid = next(g["id"] for g in results(ctx, bid)["groups"] if g["photos"][0]["path"] == str(copy))
    _delete(ctx, bid, monkeypatch, gid, 1)
    assert ctx.runner.preview(str(folder))["new_photos"] == 1
    _bid, info = run(ctx, folder)
    assert info["result"]["groups_added"] == 1 and ctx.runner.preview(str(folder))["new_photos"] == 0
    # another photo under the name of a deleted one is new, for the preview too
    paths = _delete(ctx, bid, monkeypatch, 4, 1)
    from PIL import Image
    Image.new("RGB", (64, 64), "purple").save(paths[0])
    assert ctx.runner.preview(str(folder))["new_photos"] == 1
    assert run(ctx, folder)[1]["result"]["groups_added"] == 1


def test_a_photo_deleted_during_the_run_no_longer_counts_for_bioclip(make, folder, monkeypatch):
    bot = FakeBotAI()
    ctx = make(plantnet=FakePlantNet(quota_left=0), botai=bot)
    seen, real = [], Identifier.identify

    def identify(self, paths, fps, emb, **kw):
        if kw.get("botclip"):
            seen.append((len(paths), len(emb)))
        out = real(self, paths, fps, emb, **kw)
        return out

    monkeypatch.setattr(Identifier, "identify", identify)
    from florasort.pipeline import _Run
    real_stage = _Run.botclip

    def stage(self):
        self.save(incomplete=True)
        _delete(ctx, self.batch_id, monkeypatch, 1, 1)
        real_stage(self)

    monkeypatch.setattr(_Run, "botclip", stage)
    run(ctx, folder, botclip_mode="fallback")
    assert seen and all(a == b for a, b in seen) and seen[0][0] == 2


def test_cli_continues_a_batch_with_its_own_options(make, folder, monkeypatch, capsys):
    from florasort import cli
    lists = FakeChecklists({"yk": ("云开山", ["Ficus hirta", "Bidens pilosa"], {})})
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot, checklists=lists)
    monkeypatch.setattr(cli, "_context", lambda args: ctx)
    monkeypatch.setattr(cli, "_close", lambda c: None)
    assert cli.main(["identify", str(folder), "--checklist", "yk", "--botclip", "fallback"]) == 0
    bid = batch_id(folder)
    before = results(ctx, bid)
    assert cli.main(["identify", str(folder), "--retry", "plantnet"]) == 0      # still out of quota
    after = results(ctx, bid)
    assert after["settings"] == before["settings"] and after["settings"]["checklist_id"] == "yk"
    assert [g["sources"] for g in after["groups"]] == [g["sources"] for g in before["groups"]]
    pn.refill()
    assert cli.main(["identify", str(folder), "--retry", "plantnet", "--botclip", "off"]) == 0      # given: counts
    assert results(ctx, bid)["settings"]["botclip_mode"] == "off"


def test_switching_the_stand_in_on_while_plantnet_is_used_up(make, folder):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder)
    assert results(ctx, bid)["pending"]["plantnet"] == [1, 2, 3, 4] and not bot.calls
    ctx.quota.plantnet_reported(0)
    run(ctx, folder, botclip_mode="fallback")
    res = results(ctx, bid)
    assert all(g["status"]["botclip"] == "done" for g in res["groups"]) and res["settings"]["botclip_mode"] == "fallback"
    calls = len(bot.calls)
    assert calls == 8
    # answers that were paid for survive a later run with Bot.CLIP off, except an explicit refresh
    run(ctx, folder, retry=["plantnet"])
    assert all("Bot.CLIP" in g["sources"] for g in results(ctx, bid)["groups"]) and len(bot.calls) == calls
    run(ctx, folder, refresh=True)
    assert not any("Bot.CLIP" in g["sources"] for g in results(ctx, bid)["groups"])


def test_the_stand_in_says_what_it_leaves_to_plantnet(make, folder):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    run(ctx, folder)
    pn.refill()
    ctx.quota.plantnet_reported(300)
    _bid, info = run(ctx, folder, botclip_mode="fallback")
    assert not bot.calls and any("4 组还在等 Pl@ntNet" in w for w in info["warnings"])


def test_preview_and_run_after_a_restore_and_with_a_reused_name(make, folder, monkeypatch, tmp_path):
    import shutil
    ctx = make()
    bid, _ = run(ctx, folder)
    copies = tmp_path / "copies"
    shutil.copytree(folder, copies)
    path = _delete(ctx, bid, monkeypatch, 1, 1)[0]
    shutil.copy2(copies / Path(path).name, path)                    # back from the Recycle Bin
    pv = ctx.runner.preview(str(folder))
    assert pv["new_photos"] == 0 and ctx.batches.summary(bid)["photos"] == 12
    # a second camera uses a name that a moved photo had: told, not silently left out
    g2 = results(ctx, bid)["groups"][1]
    mover.apply_group(ctx.batches.dir(bid), 2, {"choice": "cand:0", "sci": g2["candidates"][0]["sci"]}, resolver=ctx.names)
    old = g2["photos"][0]["path"]
    make_jpeg(old, (90, 90, 200), taken="2021:08:31 09:00:00", noise_seed=77)
    pv = ctx.runner.preview(str(folder))
    assert any("同名" in w and Path(old).name in w for w in pv["warnings"])
    _bid, info = run(ctx, folder)
    assert info["result"]["groups_added"] == 0 and any("请先给它们改名" in w for w in info["warnings"])


def test_a_decisions_file_that_cannot_be_replaced_does_not_fail_the_run(make, folder, monkeypatch):
    from florasort import pipeline
    ctx = make()
    run(ctx, folder)

    def fail(*a, **kw):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(pipeline, "remap_decisions", fail)
    _bid, info = run(ctx, folder, refresh=True)
    assert any("没能对应到新的候选（in use）" in w for w in info["warnings"])


def test_cli_undo_goes_on_after_a_group_that_cannot_be_moved_back(make, folder, monkeypatch, capsys):
    from florasort import cli
    ctx = make()
    bid, _ = run(ctx, folder)
    monkeypatch.setattr(cli, "_context", lambda args: ctx)
    monkeypatch.setattr(cli, "_close", lambda c: None)
    groups = results(ctx, bid)["groups"]
    for g in groups[:3]:
        mover.apply_group(ctx.batches.dir(bid), g["id"], {"choice": "cand:0", "sci": g["candidates"][0]["sci"]}, resolver=ctx.names)
    Path(groups[0]["photos"][0]["path"]).write_bytes(b"another")
    assert cli.main(["apply", bid, "--undo"]) == 1
    left = [gid for gid, d in ctx.batches.load_decisions(bid).items() if d.get("applied")]
    assert left == ["1"] and "共移回 2 组" in capsys.readouterr().out


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("project,mode", [("none", "uncertain"), ("all", "uncertain"), ("none", "all")])
def test_plantnet_answers_outlive_a_run_with_another_flora(make, folder, monkeypatch, project, mode, cached):
    """Only Bot.CLIP is added to these groups: the dissenting Pl@ntNet answer must not vanish and lift
    them to 高."""
    pn, bot = FakePlantNet({p.stem: [("Smilax china", 0.7)] for p in folder.glob("*.jpg")}), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder)
    before = results(ctx, bid)["groups"]
    calls = len(pn.calls)
    if not cached:                                                  # the cache was cleared meanwhile
        monkeypatch.setattr(pn, "cached", lambda *a, **kw: None)
    run(ctx, folder, project=project, botclip_mode=mode, retry=["botclip"])
    after = results(ctx, bid)["groups"]
    assert bot.calls and len(pn.calls) == calls
    for old, new in zip(before, after):
        assert new["status"]["plantnet"] == "done" and old["confidence"] != "高" and new["confidence"] != "高"
        top = [[[g["candidates"][i]["sci"], p] for i, p in g["sources"]["Pl@ntNet"]] for g in (old, new)]
        assert top[0] == top[1]


def test_idle_run_keeps_the_chosen_stand_in(make, folder):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder)
    before = results(ctx, bid)["settings"]
    pn.refill(1)
    ctx.quota.plantnet_reported(1)
    run(ctx, folder, botclip_mode="fallback")
    assert results(ctx, bid)["settings"] == {**before, "botclip_mode": "fallback"} and not bot.calls


def test_bot_clip_says_why_groups_wait_for_bioclip(make, folder):
    pn, bot = FakePlantNet(quota_left=0), FakeBotAI()
    ctx = make(plantnet=pn, botai=bot)
    bid, _ = run(ctx, folder)
    before = results(ctx, bid)
    ctx.quota.plantnet_reported(0)
    ctx2 = make(plantnet=pn, botai=bot, engine=FakeEngine(cache_dir=None, available=False))
    _bid, info = run(ctx2, folder, botclip_mode="fallback")
    after = results(ctx2, bid)
    assert not bot.calls and after["groups"] == before["groups"]
    assert any("4 组保持原样，没有查 Bot.CLIP" in w for w in info["warnings"])
    assert after["settings"]["model_id"] == before["settings"]["model_id"]


def test_retry_asks_as_the_groups_were_to_be_asked(make, folder, tmp_path):
    """Garden plants with the world flora and BioCLIP; the quota is used up, new photos follow without either."""
    from batch_helpers import photo_folder
    pn = FakePlantNet(quota_left=2)
    ctx = make(plantnet=pn)
    bid, _ = run(ctx, folder, project="all")
    more = photo_folder(tmp_path / "more", PLANTS[:1], start_minute=50, start_index=80)
    for p in more.glob("*.jpg"):
        p.rename(folder / p.name)
    run(ctx, folder, project="none", use_bioclip=False, botclip_mode="all")
    s = ctx.batches.summary(bid)["settings"]
    assert s["project"] == "none" and s["project_before"] == "all"
    old = results(ctx, bid)["groups"][:4]                      # the groups of the first run lost nothing
    assert all(g["status"]["bioclip"] == "done" for g in old) and [g["status"]["plantnet"] for g in old].count("pending") == 2
    pn.refill()
    asked, real = [], pn.identify
    pn.identify = lambda *a, **k: (asked.append((a, k)), real(*a, **k))[1]
    run(ctx, folder, project="none", use_bioclip=False, retry=["plantnet"])
    res = results(ctx, bid)
    assert asked and all("all" in map(str, [*a, *k.values()]) for a, k in asked)
    assert all(g["status"]["bioclip"] == "done" for g in res["groups"][:4]) and res["settings"]["project"] == "all"


def test_notice_counts_groups_without_any_result(make, folder):
    ctx = make(plantnet=FakePlantNet(quota_left=0), botai=FakeBotAI(limit=2))
    _bid, info = run(ctx, folder, use_bioclip=False, botclip_mode="fallback")
    assert "1 组先用 Bot.CLIP 识别，可以先审核；3 组暂时没有结果" in info["notice"]


def test_cancelled_refresh_without_bioclip_is_finished(make, folder):
    pn = FakePlantNet()
    ctx = make(plantnet=pn)
    bid, _ = run(ctx, folder)
    path = ctx.batches.dir(bid) / "results.json"
    res = read_json(path)                                   # "重新识别" without BioCLIP, cancelled after two groups
    write_json(path, {**res, "incomplete": True, "refresh_left": [3, 4]})
    run(ctx, folder, use_bioclip=False)
    res = results(ctx, bid)
    assert not res["incomplete"] and not res.get("refresh_left")
    assert [g["status"]["bioclip"] for g in res["groups"]] == ["done", "done", "off", "off"]


def test_new_candidates_keep_the_plantnet_answer(make, folder):
    """The last run was made without Pl@ntNet; then a photo is put into another group."""
    from florasort import mover
    ctx = make(plantnet=FakePlantNet())
    bid, _ = run(ctx, folder)
    d = ctx.batches.dir(bid)
    res = results(ctx, bid)
    x = res["groups"][1]["photos"][0]["path"]
    write_json(d / "results.json", {**res, "settings": {**res["settings"], "project": "none"}})
    mover.assign_photo(d, 1, x, take=True)
    run(ctx, folder, project="none", aside=[], changed=True)
    g1, g2 = results(ctx, bid)["groups"][:2]
    assert g1["status"]["plantnet"] == "done" and "Pl@ntNet" in g1["sources"] and "renew" not in g1
    assert g2["status"]["plantnet"] == "pending"            # made with a photo that is no longer in it
    run(ctx, folder, project="none", refresh=True)          # identified anew without it: gone
    assert results(ctx, bid)["groups"][0]["status"]["plantnet"] == "off"
