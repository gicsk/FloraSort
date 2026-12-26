"""“仅分组” (SPEC 6.2): photos are grouped, nobody is asked what they are, and the user names the groups."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from batch_helpers import PLANTS, make_ctx, photo_folder
from fakes import FakeBotAI, FakeEngine, FakePlantNet
from florasort import export, mover
from florasort.app import shutdown
from florasort.batches import read_decisions, write_decisions
from florasort.errors import PbiError
from florasort.pipeline import BatchOptions

ALL = {"project": "k-china", "use_baidu": True, "botclip_mode": "all", "llm_mode": "all"}         # what the form says while it is hidden


@pytest.fixture
def folder(tmp_path) -> Path:
    return photo_folder(tmp_path / "photos")


@pytest.fixture
def make(tmp_path):
    made = []

    def _make(**overrides):
        made.append(make_ctx(tmp_path / "home", **overrides))
        return made[-1]
    yield _make
    for ctx in made:
        shutdown(ctx)


def run(ctx, folder, *, state="done", **opts):
    """As the server does it: what the options leave out comes from the batch."""
    bid = ctx.batches.find_by_folder(str(folder))
    stored = (ctx.batches.load_results(bid).get("settings") or {}) if bid else {}
    bid, job = ctx.runner.start(str(folder), BatchOptions.from_dict(opts, settings=stored, config=ctx.config))
    assert job.wait(60)
    info = job.to_dict()
    assert info["state"] == state, info
    return bid, info


def asked(ctx) -> int:
    return len(ctx.plantnet.calls) + len(ctx.botai.calls)


def test_photos_are_grouped_and_nobody_is_asked(make, folder, tmp_path):
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, job = run(ctx, folder, group_only=True, **ALL)
    res = ctx.batches.load_results(bid)
    assert asked(ctx) == 0 and not job["warnings"] and job["title"].startswith("分组 ")
    assert [s["key"] for s in job["stages"]] == ["scan", "embed", "group", "identify"] and job["stages"][-1]["label"] == "整理照片"
    assert [len(g["photos"]) for g in res["groups"]] == [3] * 4 and all(g["photos"][0]["thumb"] for g in res["groups"])
    for g in res["groups"]:
        assert g["confidence"] == "" and g["calibrated"] is None and not g["candidates"] and set(g["status"].values()) == {"off"}
    s = res["settings"]
    assert s["group_only"] is True and s["project"] == "k-china" and s["botclip_mode"] == s["llm_mode"] == "all"       # for a later run
    assert s["grouping"]["similarity"] == "bioclip" and not s["sources"] and not res["sources"] and not res["incomplete"]
    assert sum(ctx.batches.summary(bid)["conf"].values()) == 0 and sum(ctx.batches.summary(bid)["pending"].values()) == 0
    # named by hand and moved, like every other group
    bdir = ctx.batches.dir(bid)
    write_decisions(bdir, {"1": {"choice": "other", "sci": "Ficus hirta", "cn": "粗叶榕"}})
    d = mover.apply_group(bdir, 1, resolver=ctx.names)
    assert len(d["moved"]) == 3 and Path(d["moved"][0][1]).parent.name == "Ficus hirta 粗叶榕"
    path = export.export_groups_csv(ctx.batches.load_results(bid), read_decisions(bdir), tmp_path / "out")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["confidence"], r["decided_cn"]) for r in rows][:2] == [("", "粗叶榕"), ("", "")]


def test_without_any_source(make, folder):
    ctx = make(plantnet=FakePlantNet(configured=False), botai=FakeBotAI(configured=False), engine=None)
    assert run(ctx, folder, state="error")[1]["error"]["code"] == "NO_KEY"            # identifying needs one
    assert any("仅分组" in w for w in ctx.runner.preview(str(folder))["warnings"])
    bid, job = run(ctx, folder, group_only=True, use_bioclip=False)
    res = ctx.batches.load_results(bid)
    assert len(res["groups"]) == 4 and res["settings"]["grouping"]["similarity"] == "color" and not job["warnings"]
    # BioCLIP was wanted and is not there: said once, and how it is done instead
    photo_folder(folder.parent, PLANTS[:1], start_minute=50, start_index=40)
    _bid, job = run(ctx, folder, use_bioclip=True)
    assert len(job["warnings"]) == 1 and "按颜色和拍摄时间分组" in job["warnings"][0]


def test_bioclip_fails_while_grouping(make, folder, monkeypatch):
    ctx = make()

    def fail(*_a, **_kw):
        raise PbiError("显存不足")
    monkeypatch.setattr(FakeEngine, "embed", fail)
    bid, job = run(ctx, folder, group_only=True)
    assert len(ctx.batches.load_results(bid)["groups"]) == 4 and "本次改为按颜色和拍摄时间分组" in job["warnings"][0]


def test_new_photos_of_an_identified_batch(make, folder):
    """What the earlier groups have, and what they wait for, stays."""
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, _job = run(ctx, folder, project="k-china", use_bioclip=True, botclip_mode="off")
    old = ctx.batches.load_results(bid)
    old["groups"][0]["status"].update(plantnet="pending", baidu="pending")
    old["refresh_left"], old["incomplete"] = [2], True                             # an identification that was cut short
    ctx.batches.save_results(bid, old)
    before = asked(ctx)
    photo_folder(folder.parent, PLANTS[:2], start_minute=50, start_index=40)
    _bid, job = run(ctx, folder, group_only=True)
    res = ctx.batches.load_results(bid)
    assert asked(ctx) == before and [g["confidence"] for g in res["groups"][4:]] == ["", ""]
    assert res["groups"][:4] == old["groups"] and res["refresh_left"] == [2] and res["incomplete"] and ctx.batches.summary(bid)["identify_left"] is True
    assert res["sources"] == old["sources"] and all(res["settings"][k] == old["settings"][k] for k in ("model_id", "sources", "project", "use_baidu"))
    # nothing new: only the choice is kept
    run(ctx, folder, group_only=True)
    again = ctx.batches.load_results(bid)
    assert again["groups"] == res["groups"] and again["incomplete"] and again["identify_left"]
    # a retry asks for the groups that wait, and leaves photos that have come since to a run that only groups
    photo_folder(folder.parent, PLANTS[2:3], start_minute=100, start_index=60)
    _bid, job = run(ctx, folder, retry=["plantnet"])
    res = ctx.batches.load_results(bid)
    assert res["groups"][0]["status"]["plantnet"] == "done" and len(res["groups"]) == 6 and "3 张新照片没有处理" in job["warnings"][0]
    assert res["incomplete"] and res["identify_left"]                              # as before the retry
    run(ctx, folder)
    assert len(ctx.batches.load_results(bid)["groups"]) == 7 and ctx.batches.load_results(bid)["groups"][6]["confidence"] == ""


def test_the_options_of_an_identified_batch_are_not_replaced(make, folder):
    """“新建批次” on its folder: the form sends the usual options, out of sight."""
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    mine = {"project": "all", "botclip_mode": "uncertain", "use_baidu": False, "llm_mode": "off"}
    bid, _job = run(ctx, folder, use_bioclip=False, **mine)
    for more in (0, 1):                                      # nothing new; new photos
        if more:
            photo_folder(folder.parent, PLANTS[:1], start_minute=50, start_index=40)
        run(ctx, folder, group_only=True, **{**ALL, "botclip_mode": "fallback"})
        s = ctx.batches.load_results(bid)["settings"]
        assert {k: s[k] for k in mine} == mine and s["group_only"] is True, more


def test_an_identification_that_was_cut_short(make, folder):
    """Grouping new photos does not end it: the list goes on saying so, until an identifying run has finished."""
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, _job = run(ctx, folder, use_bioclip=False, botclip_mode="off")
    old = ctx.batches.load_results(bid)
    ctx.batches.save_results(bid, {**old, "incomplete": True})             # as an older version left it
    for start in (40, 60):
        photo_folder(folder.parent, PLANTS[:1], start_minute=start, start_index=start)
        run(ctx, folder, group_only=True)
        info = ctx.batches.summary(bid)
        assert info["incomplete"] and info["identify_left"], start
    run(ctx, folder, group_only=False)
    info = ctx.batches.summary(bid)
    assert not info["incomplete"] and not info["identify_left"]


def test_updating_candidates_leaves_named_groups_alone(make, folder):
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, _job = run(ctx, folder, use_bioclip=False, botclip_mode="off")
    photo_folder(folder.parent, PLANTS[:1], start_minute=50, start_index=40)
    run(ctx, folder, group_only=True)
    groups, bdir = ctx.batches.load_results(bid)["groups"], ctx.batches.dir(bid)
    for g in (groups[0], groups[4]):
        mover.aside_photo(bdir, g["id"], g["photos"][0]["path"])
    _bid, job = run(ctx, folder, aside=[], changed=True)
    now = ctx.batches.load_results(bid)["groups"]
    assert job["result"]["groups_refreshed"] == 1 and now[4] == groups[4] and len(now[0]["used"]) == 2


def test_a_batch_of_the_old_scripts_was_identified(make, folder):
    ctx = make(plantnet=FakePlantNet())
    bid, _job = run(ctx, folder, use_bioclip=False, botclip_mode="off")
    old = ctx.batches.load_results(bid)
    old["settings"]["sources"] = []                         # as legacy.py writes it: they are at the top only
    ctx.batches.save_results(bid, old)
    assert ctx.batches.summary(bid)["settings"]["sources"] == old["sources"] != []


def test_identified_later(make, folder):
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, _job = run(ctx, folder, group_only=True, use_bioclip=False)
    first = ctx.batches.load_results(bid)["groups"]
    # without “重新识别” only new photos are identified: the user names the others, whatever the modes say
    photo_folder(folder.parent, PLANTS[:1], start_minute=50, start_index=40)
    run(ctx, folder, group_only=False, use_bioclip=False, project="none", use_baidu=False, botclip_mode="all", llm_mode="all")
    groups = ctx.batches.load_results(bid)["groups"]
    assert groups[:4] == first and groups[4]["candidates"] and len(ctx.botai.calls) <= 3
    write_decisions(ctx.batches.dir(bid), {"2": {"choice": "other", "sci": "Cymbidium ensifolium", "cn": "建兰"}})
    run(ctx, folder, group_only=False, refresh=True, project="k-china", botclip_mode="off")
    groups = ctx.batches.load_results(bid)["groups"]
    assert all(g["confidence"] and g["candidates"][0]["sci"] == sci for g, (sci, _c) in zip(groups, PLANTS))
    assert read_decisions(ctx.batches.dir(bid))["2"]["sci"] == "Cymbidium ensifolium"


def test_nothing_was_identified(make, folder):
    """“分组并识别” without new photos and without “重新识别”: the batch is still one that was only grouped."""
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, _job = run(ctx, folder, group_only=True)
    before = ctx.batches.load_results(bid)["groups"]
    run(ctx, folder, group_only=False)
    assert asked(ctx) == 0 and ctx.batches.load_results(bid)["groups"] == before
    s = ctx.batches.summary(bid)["settings"]
    assert s["group_only"] is True and not s["sources"]


def test_photos_taken_out_become_a_group_again(make, folder):
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid, _job = run(ctx, folder, group_only=True)
    path = ctx.batches.load_results(bid)["groups"][0]["photos"][0]["path"]
    mover.aside_photo(ctx.batches.dir(bid), 1, path)
    _bid, job = run(ctx, folder, aside=[path], aside_one=True)
    last = ctx.batches.load_results(bid)["groups"][-1]
    assert asked(ctx) == 0 and job["result"]["added_ids"] == [5] and [p["path"] for p in last["photos"]] == [path] and last["confidence"] == ""


def test_command_line(make, folder, monkeypatch):
    """What is named there is asked, also when the batch only groups; without options it follows the batch."""
    from florasort import cli
    ctx = make(plantnet=FakePlantNet(), botai=FakeBotAI())
    bid = ctx.runner.create(str(folder), BatchOptions(group_only=True))
    monkeypatch.setattr(cli, "_context", lambda _args: ctx)
    monkeypatch.setattr(cli, "_close", lambda _ctx: None)
    assert cli.main(["identify", str(folder), "--no-bioclip"]) == 0 and asked(ctx) == 0
    ctx.batches.save_results(bid, {**ctx.batches.load_results(bid), "groups": []})
    assert cli.main(["identify", str(folder), "--no-bioclip", "--baidu", "off", "--botclip", "off", "--llm", "off", "--project", "none"]) == 0 and asked(ctx) == 0
    ctx.batches.save_results(bid, {**ctx.batches.load_results(bid), "groups": []})
    assert cli.main(["identify", str(folder), "--no-bioclip", "--project", "all"]) == 0
    assert asked(ctx) == 4 and all(g["candidates"] for g in ctx.batches.load_results(bid)["groups"])


def test_saved_for_later(make, folder):
    ctx = make()
    bid = ctx.runner.create(str(folder), BatchOptions(group_only=True))
    assert ctx.batches.summary(bid)["settings"]["group_only"] is True
    run(ctx, folder)
    assert {g["confidence"] for g in ctx.batches.load_results(bid)["groups"]} == {""}
