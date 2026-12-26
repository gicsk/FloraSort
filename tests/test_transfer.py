"""transfer.py: a batch record on another computer or drive."""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

from batch_helpers import make_ctx, photo_folder
from fakes import FakeBotAI, FakePlantNet, make_jpeg
from PIL import Image
from florasort import batches, mover, transfer
from florasort.app import shutdown
from florasort.batches import read_decisions, write_decisions
from florasort.errors import BadInput, Conflict, NotFound
from florasort.fsutil import read_json, write_json
from florasort.pipeline import BatchOptions
from florasort.sources import plantnet


@pytest.fixture
def computers(tmp_path):
    """Two data folders: computers("a", plantnet=…) -> context."""
    made = {}

    def get(name, **kw):
        if name not in made:
            made[name] = make_ctx(tmp_path / f"home-{name}", **kw)
        return made[name]
    yield get
    for ctx in made.values():
        shutdown(ctx)


def identify(ctx, folder, **opts):
    bid, job = ctx.runner.start(str(folder), BatchOptions(**opts))
    assert job.wait(60) and job.state == "done", job.to_dict()
    return bid


def answer_cache(ctx, bid):
    """What the real clients keep of the answers (the fakes keep them to themselves)."""
    res = ctx.batches.load_results(bid)
    ctx.kv.put_many(plantnet.NS, {plantnet.cache_key(g["plantnet_fps"], "k-china", 3, "zh", True): {"results": [], "of": g["id"]} for g in res["groups"]})
    ctx.kv.put("botclip", res["groups"][0]["photos"][0]["fp"], [{"species": "Ficus hirta", "confidence": 0.5}])
    ctx.kv.put("botclip", "ab" * 10, [])                    # another batch's photo: stays here


def record(folder) -> Path:
    return next(Path(folder).glob("批次记录_*.zip"))


def texts(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from texts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from texts(v)
    elif isinstance(obj, str):
        yield obj


def choose(ctx, bid, gid):
    c = next(g for g in ctx.batches.load_results(bid)["groups"] if g["id"] == gid)["candidates"][0]
    return {"choice": "cand:0", "sci": c["sci"], "cn": c.get("cn", "")}


def test_swap_leaves_other_strings_alone():
    old, new = "E:\\照片\\云开山", "F:\\x"
    got = transfer.swap({"e:/照片/云开山\\a.JPG": ["E:\\照片\\云开山", "E:\\照片\\云开山2\\b.jpg", 3, None]}, old, new)
    assert got == {"F:\\x\\a.JPG": ["F:\\x", "E:\\照片\\云开山2\\b.jpg", 3, None]}
    assert transfer.swap("E:\\a.jpg", "E:\\", "F:\\") == "F:\\a.jpg"


def test_batch_goes_to_another_computer_and_on(computers, tmp_path):
    a, b = computers("a", plantnet=FakePlantNet(), botai=FakeBotAI()), computers("b", plantnet=FakePlantNet())
    here = photo_folder(tmp_path / "E" / "照片")
    bid = identify(a, here)
    d = a.batches.dir(bid)
    res = a.batches.load_results(bid)
    first = [p["path"] for p in res["groups"][0]["photos"]]
    (here / (Path(first[0]).stem + ".CR2")).write_bytes(b"raw")
    mover.apply_group(d, 1, choose(a, bid, 1), resolver=a.names)
    x = res["groups"][1]["photos"][0]["path"]
    mover.aside_photo(d, 2, x)
    mover.assign_photo(d, 3, x)
    write_decisions(d, {**read_decisions(d), "4": choose(a, bid, 4)})
    answer_cache(a, bid)
    path = transfer.export_batch(a.batches, a.kv, bid, here)
    assert path == record(here) and path.stat().st_size < 400_000
    with zipfile.ZipFile(path) as zf:                       # nothing in it leads to this computer, except the folder's old name
        for name in ("results.json", "decisions.json"):
            assert not [s for s in texts(json.loads(zf.read(name))) if str(tmp_path).lower() in s.lower()]

    there = tmp_path / "F" / "drive" / here.name            # the disk is connected under another letter
    there.parent.mkdir(parents=True)
    shutil.move(str(here), str(there))
    seen = b.runner.preview(str(there))
    assert seen["record"]["groups"] == 4 and seen["record"]["moved"] == 1 and seen["existing"] is False
    out = transfer.import_batch(b.batches, b.kv, there)
    assert out["groups"] == 4 and out["missing"] == 0 and out["unmoved"] == 0
    d2, r2 = b.batches.dir(out["batch_id"]), b.batches.load_results(out["batch_id"])
    assert r2["folder"] == str(there) and [g["confidence"] for g in r2["groups"]] == [g["confidence"] for g in res["groups"]]
    dec = read_decisions(d2)
    assert [len(batches.members(g, dec.get(str(g["id"])))) for g in r2["groups"]] == [len(first), len(res["groups"][1]["photos"]) - 1,
                                                                                      len(res["groups"][2]["photos"]) + 1, len(res["groups"][3]["photos"])]
    assert all((d2 / p["thumb"]).is_file() for g in r2["groups"] for p in g["photos"])
    assert b.batches.summary(out["batch_id"])["moved"] == 1 and b.runner.preview(str(there))["record"] is None
    # review goes on there: the moved group comes back, with its RAW; the chosen one is moved
    mover.undo_group(d2, 1)
    assert (there / Path(first[0]).name).exists() and (there / (Path(first[0]).stem + ".CR2")).exists()
    mover.apply_group(d2, 4, resolver=b.names)
    assert (d2 / "moves.csv").read_text(encoding="utf-8-sig").count(str(there)) >= 4
    # identifying anew costs nothing: the answers came along
    client = plantnet.PlantNetClient(b.secrets, b.kv, b.quota, None)
    assert [client.cached(g["plantnet_fps"], "k-china", 3, "zh", True)["of"] for g in r2["groups"]] == [1, 2, 3, 4]
    assert b.kv.count("botclip") == 1 and b.kv.get("botclip", res["groups"][0]["photos"][0]["fp"])


def test_record_on_a_computer_that_has_the_batch(computers, tmp_path):
    ctx = computers("a", plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "photos")
    bid = identify(ctx, folder)
    transfer.export_batch(ctx.batches, ctx.kv, bid, folder)
    write_decisions(ctx.batches.dir(bid), {"2": choose(ctx, bid, 2)})
    with pytest.raises(Conflict) as e:
        transfer.import_batch(ctx.batches, ctx.kv, folder)
    assert e.value.code == "BATCH_EXISTS" and read_decisions(ctx.batches.dir(bid))
    out = transfer.import_batch(ctx.batches, ctx.kv, folder, replace=True, backup_dir=ctx.paths.exports)
    assert out["batch_id"] == bid and read_decisions(ctx.batches.dir(bid)) == {} and len(ctx.batches.list()) == 1
    backup = list(ctx.paths.exports.glob("*批次记录_*.zip"))
    with zipfile.ZipFile(backup[0]) as zf:
        assert "2" in json.loads(zf.read("decisions.json"))


def test_copy_made_before_the_groups_were_moved(computers, tmp_path):
    a, b = computers("a", plantnet=FakePlantNet()), computers("b", plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "one" / "photos")
    bid = identify(a, folder)
    copy = tmp_path / "two" / "photos"
    shutil.copytree(folder, copy)
    mover.apply_group(a.batches.dir(bid), 1, choose(a, bid, 1), resolver=a.names)
    shutil.copy2(transfer.export_batch(a.batches, a.kv, bid, folder), copy)
    out = transfer.import_batch(b.batches, b.kv, copy)
    d = read_decisions(b.batches.dir(out["batch_id"]))["1"]
    assert out["unmoved"] == 1 and out["missing"] == 0 and "applied" not in d and d["choice"] == "cand:0"
    # the other way round: moved after the export
    c = computers("c", plantnet=FakePlantNet())
    out = transfer.import_batch(c.batches, c.kv, folder)
    assert out["missing"] == 0
    mover.apply_group(a.batches.dir(bid), 2, choose(a, bid, 2), resolver=a.names)
    out = transfer.import_batch(c.batches, c.kv, folder, replace=True)
    assert out["missing"] == len(a.batches.load_results(bid)["groups"][1]["photos"])


def _rewrite(path, change):
    """The record with its parts changed: change({name: bytes}) in place."""
    with zipfile.ZipFile(path) as zf:
        parts = {n: zf.read(n) for n in zf.namelist()}
    change(parts)
    with zipfile.ZipFile(path, "w") as zf:
        for n, data in parts.items():
            zf.writestr(n, data)


def _json_part(name, change):
    def do(parts):
        obj = json.loads(parts[name])
        change(obj)
        parts[name] = json.dumps(obj).encode()
    return do


@pytest.mark.parametrize("change", [
    _json_part("results.json", lambda r: r["groups"][0]["photos"][0].update(path="C:\\Windows\\win.ini")),
    _json_part("results.json", lambda r: r["groups"][0]["photos"][0].update(path="{folder}\\..\\other.jpg")),
    _json_part("results.json", lambda r: r["groups"][0]["photos"][0].update(path="{folder}\\C:\\x.jpg")),
    _json_part("results.json", lambda r: r["groups"].append(dict(r["groups"][0]))),
    _json_part("results.json", lambda r: r["groups"][0].update(id="1")),
    _json_part("results.json", lambda r: r.update(groups=[])),
    _json_part("decisions.json", lambda d: d.update({"1": {"added": [{"path": "C:\\x.jpg"}]}})),
    _json_part("decisions.json", lambda d: d.update({"1": {"moved": [["{folder}\\a.jpg", "{folder}/../../b.jpg"]]}})),
    _json_part("decisions.json", lambda d: d.update({"1": []})),
    _json_part("decisions.json", lambda d: d.update({"1": {"moved": [["{folder}\\\\a.jpg", "C:\\\\elsewhere\\\\a.jpg"]]}})),
    _json_part("decisions.json", lambda d: d.update({"1": {"in_place": ["C:\\\\elsewhere\\\\a.jpg"]}})),
    _json_part("decisions.json", lambda d: d.update({"1": {"deleted": 5}})),
    _json_part("decisions.json", lambda d: d.update({"1": {"deleted_fp": 5}})),
    _json_part("results.json", lambda r: r["groups"][0]["photos"][0].update(fp=[1])),
    _json_part("results.json", lambda r: r["groups"][0].update(status=3)),
    _json_part("results.json", lambda r: r["groups"][0]["candidates"][0].update(related=7)),
    _json_part("results.json", lambda r: r["groups"][0]["candidates"][0].update(evidence={"Pl@ntNet": {"p": "x"}})),
    _json_part("results.json", lambda r: r["groups"][0]["photos"][0].update(gps=["a"])),
    _json_part("manifest.json", lambda m: m.update(version=99)),
    _json_part("manifest.json", lambda m: m.update(format="other")),
    lambda parts: parts.pop("results.json"),
    lambda parts: parts.update({"results.json": b"{"}),
])
def test_records_that_are_refused(computers, tmp_path, change):
    a, b = computers("a", plantnet=FakePlantNet()), computers("b")
    folder = photo_folder(tmp_path / "photos")
    path = transfer.export_batch(a.batches, a.kv, identify(a, folder), folder)
    _rewrite(path, change)
    with pytest.raises((BadInput, NotFound)):
        transfer.import_batch(b.batches, b.kv, folder)
    with pytest.raises(BadInput):
        transfer.import_batch(b.batches, b.kv, folder, path.name)
    assert b.batches.list() == [] and os.listdir(b.batches.root) == []


def test_what_a_foreign_record_may_not_bring(computers, tmp_path):
    a, b = computers("a", plantnet=FakePlantNet()), computers("b")
    folder = photo_folder(tmp_path / "photos")
    bid = identify(a, folder)
    answer_cache(a, bid)
    path = transfer.export_batch(a.batches, a.kv, bid, folder)

    def change(parts):
        r = json.loads(parts["results.json"])
        c = r["groups"][0]["candidates"][0]
        c.update(related=["javascript:alert(1)", "http://x/y.jpg", "https://bs.plantnet.org/a"], gallery_ref="https://evil/x.png")
        r["groups"][0]["photos"][0]["thumb"] = "https://evil/t.png"
        parts["results.json"] = json.dumps(r).encode()
        parts["../../evil.txt"] = b"x"
        parts["thumbs/evil.exe"] = b"x"
        ans = json.loads(parts["answers.json"])
        ans["plantnet"].append({"fps": ["ffffffffff"], "project": "k-china", "nb": 3, "lang": "zh", "value": {"results": []}})
        ans["botclip"]["ffffffffff"] = []
        parts["answers.json"] = json.dumps(ans).encode()
    _rewrite(path, change)
    n = b.kv.count()
    out = transfer.import_batch(b.batches, b.kv, folder)
    g = b.batches.load_results(out["batch_id"])["groups"][0]
    assert g["candidates"][0]["related"] == ["https://bs.plantnet.org/a"] and not g["candidates"][0]["gallery_ref"] and not g["photos"][0]["thumb"]
    assert sorted(p.name for p in b.batches.dir(out["batch_id"]).iterdir()) == ["batch.json", "decisions.json", "record_id", "results.json", "thumbs"]
    assert not list(tmp_path.rglob("evil*")) and b.kv.count("botclip") == 1 and b.kv.count() - n == 4 + 1


def test_record_without_its_photos_is_refused(computers, tmp_path):
    a, b = computers("a", plantnet=FakePlantNet()), computers("b")
    folder = photo_folder(tmp_path / "photos")
    path = transfer.export_batch(a.batches, a.kv, identify(a, folder), folder)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(NotFound, match="没有批次记录文件"):
        transfer.import_batch(b.batches, b.kv, empty)
    shutil.copy2(path, empty)
    with pytest.raises(BadInput, match="没有这个批次的照片"):
        transfer.import_batch(b.batches, b.kv, empty)
    for i, p in enumerate(sorted(folder.glob("*.jpg"))):     # same names, other pictures
        make_jpeg(empty / p.name, (i * 9 % 250, 90, 10), noise_seed=500 + i)
    with pytest.raises(BadInput, match="不是这个批次的"):
        transfer.import_batch(b.batches, b.kv, empty)
    assert b.batches.list() == []


def test_folder_with_another_drive_letter(computers, tmp_path):
    ctx = computers("a", plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "E" / "photos")
    bid = identify(ctx, folder)
    d = ctx.batches.dir(bid)
    mover.apply_group(d, 1, choose(ctx, bid, 1), resolver=ctx.names)
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    assert ctx.runner.preview(str(folder))["moved_from"] is None
    shutil.move(str(folder), str(now))
    assert ctx.runner.preview(str(now))["moved_from"] == {"batch_id": bid, "folder": str(folder)}
    calls = len(ctx.plantnet.calls)
    out = transfer.relocate(ctx.batches, bid, now)
    assert out["missing"] == 0 and ctx.batches.find_by_folder(now) == bid and ctx.batches.summary(bid)["folder"] == str(now)
    mover.undo_group(d, 1)
    assert not (now / "Ficus hirta 粗叶榕").exists() and len(list(now.glob("*.jpg"))) == sum(len(g["photos"]) for g in ctx.batches.load_results(bid)["groups"])
    assert identify(ctx, now) == bid and len(ctx.plantnet.calls) == calls
    # not a folder with these photos, nor one that has a batch of its own
    other = photo_folder(tmp_path / "other")
    for p in other.glob("*.jpg"):
        p.rename(p.with_name("Z" + p.name))
    with pytest.raises(BadInput):
        transfer.relocate(ctx.batches, bid, other)
    identify(ctx, other)
    with pytest.raises(Conflict):
        transfer.relocate(ctx.batches, bid, other)
    assert ctx.batches.summary(bid)["folder"] == str(now)
    # the old place is free: a new folder there gets a batch of its own
    again = photo_folder(tmp_path / "E" / "photos")
    assert again == folder and identify(ctx, again) != bid


def test_unwritable_record_stays_as_it_was(computers, tmp_path, monkeypatch):
    ctx = computers("a", plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "E" / "photos")
    bid = identify(ctx, folder)
    d = ctx.batches.dir(bid)
    mover.aside_photo(d, 1, ctx.batches.load_results(bid)["groups"][0]["photos"][0]["path"])
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))
    before, real = read_decisions(d), write_json

    def fail(path, obj, *a):
        if Path(path).name == "results.json":
            raise OSError(28, "full")
        real(path, obj, *a)
    monkeypatch.setattr(transfer, "write_json", fail)
    with pytest.raises(Exception, match="没有改动"):
        transfer.relocate(ctx.batches, bid, now)
    assert read_decisions(d) == before and read_json(d / "results.json")["folder"] == str(folder)


def _exported(computers, tmp_path, name="a"):
    ctx = computers(name, plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "photos")
    bid = identify(ctx, folder)
    return ctx, folder, bid, transfer.export_batch(ctx.batches, ctx.kv, bid, folder)


def test_unreadable_record_is_not_replaced(computers, tmp_path):
    """results.json is damaged or held by another program: the decisions beside it are not given up."""
    ctx, folder, bid, _path = _exported(computers, tmp_path)
    d = ctx.batches.dir(bid)
    write_decisions(d, {"2": choose(ctx, bid, 2)})
    whole = (d / "results.json").read_bytes()
    (d / "results.json").write_bytes(whole[:len(whole) // 2])
    for replace in (False, True):
        with pytest.raises(Exception, match="读不出来") as e:
            transfer.import_batch(ctx.batches, ctx.kv, folder, replace=replace, backup_dir=ctx.paths.exports)
        assert e.value.code == "RECORD_UNREADABLE"
    assert read_decisions(d)["2"]["sci"] and (d / "results.json").read_bytes() == whole[:len(whole) // 2]


def test_run_that_starts_during_an_import(computers, tmp_path, monkeypatch):
    """The user starts to identify the folder while the record is still being unpacked."""
    ctx, folder, bid, _path = _exported(computers, tmp_path)
    b = computers("b", plantnet=FakePlantNet())
    real = transfer._unpack

    def slow(*a):
        out = real(*a)
        identify(b, folder)
        return out
    monkeypatch.setattr(transfer, "_unpack", slow)
    with pytest.raises(Conflict) as e:
        transfer.import_batch(b.batches, b.kv, folder)
    assert e.value.code == "BATCH_EXISTS" and len(b.batches.list()) == 1
    assert not list(b.batches.root.glob(".import-*"))


def test_photos_that_were_geotagged_since(computers, tmp_path):
    ctx, folder, bid, _path = _exported(computers, tmp_path)
    for p in folder.glob("*.jpg"):
        with Image.open(p) as im:
            exif = im.getexif()
            exif[0x010E] = "a caption written later"
            data = im.copy()
        data.save(p, exif=exif, quality=95)
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))
    assert ctx.runner.preview(str(now))["moved_from"]["batch_id"] == bid
    assert transfer.relocate(ctx.batches, bid, now)["missing"] == 0


@pytest.mark.parametrize("back", [True, False])
def test_crash_while_the_folder_is_changed(computers, tmp_path, monkeypatch, back):
    ctx, folder, bid, _path = _exported(computers, tmp_path)
    d = ctx.batches.dir(bid)
    x = ctx.batches.load_results(bid)["groups"][1]["photos"][0]["path"]
    mover.aside_photo(d, 2, x)
    before, real = read_decisions(d), write_json
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))

    def crash(path, obj, *a):
        if Path(path).name == "results.json":
            raise KeyboardInterrupt
        real(path, obj, *a)
    monkeypatch.setattr(transfer, "write_json", crash)
    with pytest.raises(KeyboardInterrupt):
        transfer.relocate(ctx.batches, bid, now)
    monkeypatch.undo()
    if back:                                                # the next start of the program
        transfer.recover(ctx.batches)
        assert read_decisions(d) == before and not (d / transfer.JOURNAL).exists()
    transfer.relocate(ctx.batches, bid, now)                # also without one
    aside = batches.aside_photos(ctx.batches.load_results(bid)["groups"], read_decisions(d))
    assert [p["path"] for p in aside] == [str(now / Path(x).name)]


def test_interrupted_import_is_put_right_at_the_next_start(computers, tmp_path):
    ctx, _folder, bid, _path = _exported(computers, tmp_path)
    d = ctx.batches.dir(bid)
    write_decisions(d, {"2": choose(ctx, bid, 2)})
    os.rename(d, d.with_name(f".import-old-{bid}"))         # the program ended between the two renames
    (d.with_name(".import-new-abc")).mkdir()
    assert ctx.batches.list() == []
    transfer.recover(ctx.batches)
    assert read_decisions(d)["2"]["sci"] and [p.name for p in ctx.batches.root.iterdir()] == [bid]


def test_damaged_file_beside_a_good_one(computers, tmp_path):
    _a, folder, _bid, path = _exported(computers, tmp_path)
    b = computers("b")
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo("manifest.json")
    data = bytearray(path.read_bytes())
    at = info.header_offset + 30 + len("manifest.json") + 5
    data[at] ^= 0xFF
    bad = path.with_name("批次记录_20200101-000000.zip")
    bad.write_bytes(bytes(data))
    assert transfer.find_record(folder)["file"] == path.name
    with pytest.raises(BadInput):
        transfer.import_batch(b.batches, b.kv, folder, bad.name)
    assert transfer.import_batch(b.batches, b.kv, folder)["groups"] == 4


def test_rename_is_tried_again(computers, tmp_path, monkeypatch):
    _a, folder, _bid, _path = _exported(computers, tmp_path)
    b, real, fails = computers("b"), os.rename, [1, 1]

    def rename(src, dst):
        if ".import-new-" in str(src) and fails:
            fails.pop()
            raise PermissionError(5, "in use")
        real(src, dst)
    monkeypatch.setattr(transfer.os, "rename", rename)
    assert transfer.import_batch(b.batches, b.kv, folder)["groups"] == 4 and not fails


def test_newer_record_is_offered_after_the_folder_was_changed(computers, tmp_path):
    """An import or a new folder is no change of the record itself."""
    a, folder, bid, path = _exported(computers, tmp_path)
    d = a.batches.dir(bid)
    for p in ("results.json", "decisions.json"):
        if (d / p).exists():
            os.utime(d / p, (1_700_000_000, 1_700_000_000))
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))
    seen = a.runner.preview(str(now))
    assert seen["moved_from"]["batch_id"] == bid and seen["record"]["file"] == path.name      # both are told
    transfer.relocate(a.batches, bid, now)
    seen = a.runner.preview(str(now))
    assert seen["moved_from"] is None and seen["record"]["file"] == path.name
    transfer.import_batch(a.batches, a.kv, now, replace=True, backup_dir=a.paths.exports)
    assert a.runner.preview(str(now))["record"] is None


def test_own_newer_batch_is_offered_before_an_older_file(computers, tmp_path):
    a, folder, bid, _path = _exported(computers, tmp_path)
    later = 4_000_000_000
    write_decisions(a.batches.dir(bid), {"1": choose(a, bid, 1)})
    os.utime(a.batches.dir(bid) / "decisions.json", (later, later))
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))
    seen = a.runner.preview(str(now))
    assert seen["moved_from"]["batch_id"] == bid and seen["record"] is None


def test_record_is_offered_beside_a_folder_that_was_only_saved(computers, tmp_path):
    _a, folder, _bid, _path = _exported(computers, tmp_path)
    b = computers("b", plantnet=FakePlantNet())
    b.runner.create(str(folder), BatchOptions())
    assert b.runner.preview(str(folder))["record"]["groups"] == 4
    assert transfer.import_batch(b.batches, b.kv, folder)["groups"] == 4


def test_history_saved_by_a_spreadsheet_program(computers, tmp_path):
    ctx, folder, bid, _path = _exported(computers, tmp_path)
    d = ctx.batches.dir(bid)
    mover.apply_group(d, 1, choose(ctx, bid, 1), resolver=ctx.names)
    text = (d / "moves.csv").read_text(encoding="utf-8-sig")
    (d / "moves.csv").write_bytes(text.encode("gbk"))
    assert transfer.export_batch(ctx.batches, ctx.kv, bid, tmp_path / "out").is_file()
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))
    transfer.relocate(ctx.batches, bid, now)
    assert str(now) in (d / "moves.csv").read_text(encoding="utf-8-sig") and "粗叶榕" in (d / "moves.csv").read_text(encoding="utf-8-sig")


def test_folder_called_like_a_temporary_one_is_listed(computers, tmp_path):
    ctx = computers("a", plantnet=FakePlantNet())
    for name in ("_import-2024", ".import-2024"):
        bid = identify(ctx, photo_folder(tmp_path / name[0], name=name, start_minute=len(name)))
        assert bid in [b["batch_id"] for b in ctx.batches.list()]


def test_batch_without_photos_is_not_taken_for_another_folder(computers, tmp_path, monkeypatch):
    ctx = computers("a", plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "one", name="100CANON")
    bid = identify(ctx, folder)
    monkeypatch.setattr("florasort.trash.can_recycle", lambda p: False)
    for g in ctx.batches.load_results(bid)["groups"]:
        for p in g["photos"]:
            mover.delete_photo(ctx.batches.dir(bid), g["id"], p["path"])
    os.rename(folder, tmp_path / "gone")
    assert ctx.runner.preview(str(photo_folder(tmp_path / "two", name="100CANON", start_index=50)))["moved_from"] is None


def test_other_photos_with_the_names_of_moved_ones(computers, tmp_path):
    """A moved group whose species folder was filed away; a second camera uses the same numbers now."""
    a = computers("a", plantnet=FakePlantNet())
    folder = photo_folder(tmp_path / "photos")
    bid = identify(a, folder)
    names = [Path(p["path"]).name for p in a.batches.load_results(bid)["groups"][0]["photos"]]
    d = mover.apply_group(a.batches.dir(bid), 1, choose(a, bid, 1), resolver=a.names)
    shutil.move(os.path.dirname(d["moved"][0][1]), tmp_path / "archive")
    for i, n in enumerate(names):
        make_jpeg(folder / n, (30 * i, 200, 90), noise_seed=900 + i, taken=f"2023:05:0{i + 1} 09:00:00")
    transfer.export_batch(a.batches, a.kv, bid, folder)
    b = computers("b", plantnet=FakePlantNet())
    out = transfer.import_batch(b.batches, b.kv, folder)
    assert out["unmoved"] == 0 and read_decisions(b.batches.dir(out["batch_id"]))["1"]["applied"]
    with pytest.raises(mover.MoveRefused):
        mover.apply_group(b.batches.dir(out["batch_id"]), 1, resolver=b.names)


def test_record_file_that_cannot_be_read_yet(computers, tmp_path, monkeypatch):
    _a, folder, _bid, path = _exported(computers, tmp_path)
    b = computers("b")
    monkeypatch.setattr(transfer, "is_cloud_only", lambda p: str(p).endswith(".zip"))
    with pytest.raises(BadInput, match="只在云端"):
        transfer.import_batch(b.batches, b.kv, folder)
    monkeypatch.undo()
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole) // 2])
    with pytest.raises(BadInput, match="没有复制完整"):
        transfer.import_batch(b.batches, b.kv, folder)
    older, newer = path.with_name("批次记录_20200101-000000.zip"), path.with_name("批次记录_20990101-000000.zip")
    older.write_bytes(whole)
    path.rename(newer)
    out = transfer.import_batch(b.batches, b.kv, folder)            # the older one is good: said, not hidden
    assert out["groups"] == 4 and out["skipped"] == [newer.name]


def test_crash_after_the_folder_was_changed(computers, tmp_path, monkeypatch):
    """Both files are written, the summary of the list is not."""
    ctx, folder, bid, _path = _exported(computers, tmp_path)
    now = tmp_path / "F" / folder.name
    now.parent.mkdir()
    shutil.move(str(folder), str(now))
    real = write_json

    def crash(path, obj, *a):
        if Path(path).name == "batch.json":
            raise KeyboardInterrupt
        real(path, obj, *a)
    monkeypatch.setattr(transfer, "write_json", crash)
    with pytest.raises(KeyboardInterrupt):
        transfer.relocate(ctx.batches, bid, now)
    monkeypatch.undo()
    transfer.recover(ctx.batches)
    assert ctx.batches.summary(bid)["folder"] == str(now) and ctx.batches.find_by_folder(now) == bid
