"""mover: apply / undo in tmp folders only (SPEC 5.3, test plan: same names never overwritten,
photos must be inside the batch folder, bad characters, retry on locked files, long paths)."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from batch_helpers import FakeResolver
from florasort import batches, mover, trash
from florasort.batches import decision_state, moved_group_ids, read_decisions, write_decisions
from florasort.errors import PbiError
from florasort.fsutil import write_json
from florasort.paths import long_path


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(mover, "_sleep", slept.append)
    return slept


def _setup(tmp_path: Path, names=("IMG_1.jpg", "IMG_2.jpg"), folder: Path | None = None, gid=1):
    """A photo folder with a batch dir whose group `gid` holds `names`."""
    folder = folder or tmp_path / "photos" / "2021-8-30"
    os.makedirs(long_path(str(folder)), exist_ok=True)
    photos = []
    for n in names:
        p = os.path.join(str(folder), n)
        with open(long_path(p), "wb") as fh:
            fh.write(n.encode())
        photos.append({"path": p, "fp": "", "thumb": "", "time": ""})
    bdir = tmp_path / "batch"
    bdir.mkdir(exist_ok=True)
    write_json(bdir / "results.json", {"schema": 2, "folder": str(folder),
                                       "groups": [{"id": gid, "photos": photos, "candidates": []}]})
    return folder, bdir, [p["path"] for p in photos]


def _exists(p: str) -> bool:
    return os.path.exists(long_path(p))


def _moves(bdir: Path) -> list[dict]:
    with open(bdir / "moves.csv", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


R = FakeResolver()


def test_apply_and_undo_roundtrip(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    target = folder / "Ficus hirta 粗叶榕"
    assert d["applied"] and len(d["moved"]) == 2
    assert all(not _exists(p) for p in paths)
    assert sorted(os.listdir(target)) == ["IMG_1.jpg", "IMG_2.jpg"]
    assert read_decisions(bdir)["1"]["moved"] == d["moved"]
    assert mover.current_path(bdir, paths[0]) == str(target / "IMG_1.jpg")
    rows = _moves(bdir)
    assert [r["action"] for r in rows] == ["move", "move"] and rows[0]["group"] == "1"
    assert list(rows[0]) == ["time", "group", "action", "from", "to"]
    with pytest.raises(mover.MoveRefused):
        mover.apply_group(bdir, 1, resolver=R)                # already moved

    d = mover.undo_group(bdir, "1")
    assert "applied" not in d and "moved" not in d and d["choice"] == "cand:0"
    assert all(_exists(p) for p in paths)
    assert not target.exists()                                 # created folder removed again
    assert [r["action"] for r in _moves(bdir)] == ["move", "move", "undo", "undo"]
    assert mover.current_path(bdir, paths[0]) == paths[0]
    with pytest.raises(mover.MoveRefused):
        mover.undo_group(bdir, 1)


def test_accepted_name_folder_and_existing_synonym_folder(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Callerya reticulata", "cn": "网络鸡血藤"}, resolver=R)
    assert os.path.dirname(d["moved"][0][1]) == str(folder / "Wisteriopsis reticulata 网络鸡血藤")
    mover.undo_group(bdir, 1)
    old = folder / "Callerya reticulata 老文件夹"
    old.mkdir()
    folder_, exists = mover.source_species_folder(folder, "Wisteriopsis reticulata", "", R)
    assert (folder_, exists) == (str(old), True)
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Wisteriopsis reticulata", "cn": ""}, resolver=R)
    assert os.path.dirname(d["moved"][0][1]) == str(old)


def test_batch_folder_already_named_after_the_species(tmp_path):
    """A batch run on "...\\Acacia mangium 马占相思" must not nest a second folder of the same name."""
    folder, bdir, paths = _setup(tmp_path, folder=tmp_path / "photos" / "Callerya reticulata 网络鸡血藤")
    assert mover.source_species_folder(folder, "Wisteriopsis reticulata", "", R) == (str(folder), True)
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Wisteriopsis reticulata", "cn": "网络鸡血藤"},
                          resolver=R)
    assert d["applied"] and d["moved"] == [] and d["in_place"] == paths
    assert all(_exists(p) for p in paths) and sorted(os.listdir(folder)) == ["IMG_1.jpg", "IMG_2.jpg"]
    assert [r["action"] for r in _moves(bdir)] == ["in_place", "in_place"]
    kept = mover.merge_page_save(bdir, {"1": {"choice": "cand:0", "sci": "x"}})
    assert kept["1"]["in_place"] == paths and kept["1"]["sci"] == "Wisteriopsis reticulata"
    d = mover.undo_group(bdir, 1)
    assert "applied" not in d and "in_place" not in d and all(_exists(p) for p in paths)
    # another species still gets its own subfolder
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    assert len(d["moved"]) == 2 and "in_place" not in d
    assert os.path.dirname(d["moved"][0][1]) == str(folder / "Ficus hirta 粗叶榕")


def test_same_name_is_never_overwritten(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    target = folder / "Ficus hirta 粗叶榕"
    target.mkdir()
    (target / "IMG_1.jpg").write_bytes(b"already here")
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    assert (target / "IMG_1.jpg").read_bytes() == b"already here"
    assert (target / "IMG_1_1.jpg").read_bytes() == b"IMG_1.jpg"
    assert d["moved"][0][1] == str(target / "IMG_1_1.jpg")
    mover.undo_group(bdir, 1)
    assert Path(paths[0]).read_bytes() == b"IMG_1.jpg"
    assert (target / "IMG_1.jpg").exists()                     # folder kept: it was not empty


def test_excluded_photos_stay(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    mover.aside_photo(bdir, 1, paths[1])
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "", "exclude": []}, resolver=R)
    assert len(d["moved"]) == 1 and _exists(paths[1])
    assert (folder / "Ficus hirta" / "IMG_1.jpg").exists()


@pytest.mark.parametrize("decision, msg", [
    ({"choice": "skip", "sci": "Ficus hirta"}, "还没有选定"),
    ({"choice": "", "sci": "Ficus hirta"}, "还没有选定"),
    ({"choice": "other", "sci": "粗叶榕"}, "不是可识别的学名"),
])
def test_refused_decisions(tmp_path, decision, msg):
    _folder, bdir, paths = _setup(tmp_path)
    with pytest.raises(mover.MoveRefused, match=msg):
        mover.apply_group(bdir, 1, decision, resolver=R)
    assert all(_exists(p) for p in paths)


def test_everything_excluded_or_unknown_group(tmp_path):
    _folder, bdir, paths = _setup(tmp_path)
    write_decisions(bdir, {"1": {"exclude": paths}})                  # as an earlier version left it
    with pytest.raises(mover.MoveRefused, match="没有照片了"):
        mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
    with pytest.raises(mover.MoveRefused, match="找不到第 7 组"):
        mover.apply_group(bdir, 7, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)


def test_source_must_be_inside_batch_folder(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "X.jpg").write_bytes(b"x")
    res = {"schema": 2, "folder": str(folder),
           "groups": [{"id": 1, "photos": [{"path": str(outside / "X.jpg")}, {"path": paths[0]}]}]}
    write_json(bdir / "results.json", res)
    with pytest.raises(mover.MoveRefused, match="不在批次文件夹内"):
        mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
    assert (outside / "X.jpg").exists() and _exists(paths[0])
    assert not (outside / "Ficus hirta").exists()


def test_bad_characters_in_names(tmp_path):
    folder, bdir, _paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Ficus hirta", "cn": '粗叶<榕>:"/\\|?*. '},
                          resolver=R)
    assert os.path.dirname(d["moved"][0][1]) == str(folder / "Ficus hirta 粗叶榕")
    assert mover.safe_folder_name('a<b>c:d"e/f\\g|h?i*j. ') == "abcdefghij"
    assert mover.safe_folder_name("CON") == "_CON"
    assert mover.safe_folder_name("  Ficus   hirta  ") == "Ficus hirta"


def test_folder_pattern(tmp_path):
    folder, bdir, _paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R,
                          pattern="{cn} {accepted} {family} {nope}")
    assert os.path.dirname(d["moved"][0][1]) == str(folder / "粗叶榕 Ficus hirta Moraceae")


def test_retry_while_file_is_locked(tmp_path, monkeypatch, no_sleep):
    folder, bdir, paths = _setup(tmp_path, names=("IMG_1.jpg",))
    real = os.rename
    failures = {"n": 2}

    def flaky(src, dst):
        if failures["n"] > 0:
            failures["n"] -= 1
            raise OSError(0, "另一个程序正在使用此文件", src, 32)
        return real(src, dst)

    monkeypatch.setattr(mover.os, "rename", flaky)
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
    assert len(d["moved"]) == 1 and no_sleep == [0.5, 1.0]


def test_locked_file_gives_move_failed_and_rolls_back(tmp_path, monkeypatch, no_sleep):
    folder, bdir, paths = _setup(tmp_path)
    real = os.rename

    def locked(src, dst):
        if os.path.basename(src) == "IMG_2.jpg":
            raise OSError(0, "拒绝访问", src, 5)
        return real(src, dst)

    monkeypatch.setattr(mover.os, "rename", locked)
    with pytest.raises(PbiError) as ei:
        mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
    assert ei.value.code == "MOVE_FAILED" and "IMG_2.jpg" in ei.value.message
    assert no_sleep == list(mover.MOVE_RETRY_DELAYS)
    assert all(_exists(p) for p in paths)                      # IMG_1 was put back
    assert not (folder / "Ficus hirta").exists()
    assert "applied" not in (read_decisions(bdir).get("1") or {})
    assert [r["action"] for r in _moves(bdir)] == ["move", "undo"]


def test_other_os_errors_are_not_retried(tmp_path, monkeypatch, no_sleep):
    _folder, bdir, paths = _setup(tmp_path, names=("IMG_1.jpg",))

    def broken(src, dst):
        raise OSError(0, "设备未就绪", src, 21)

    monkeypatch.setattr(mover.os, "rename", broken)
    with pytest.raises(PbiError) as ei:
        mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
    assert ei.value.code == "MOVE_FAILED" and no_sleep == []
    assert _exists(paths[0])


def test_long_paths(tmp_path):
    deep = tmp_path / "photos"
    for i in range(6):
        deep = deep / (f"很长的文件夹名称-{i}-" + "x" * 30)
    folder, bdir, paths = _setup(tmp_path, folder=deep)
    assert len(paths[0]) > 260
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    assert all(_exists(dst) for _src, dst in d["moved"]) and not any(_exists(p) for p in paths)
    assert mover.current_path(bdir, paths[1]) == d["moved"][1][1]
    mover.undo_group(bdir, 1)
    assert all(_exists(p) for p in paths)


def test_undo_skips_missing_files_and_keeps_choice(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    os.remove(d["moved"][0][1])                                # the user deleted one moved photo
    d = mover.undo_group(bdir, 1)
    assert d["sci"] == "Ficus hirta" and _exists(paths[1]) and not _exists(paths[0])


def test_merge_page_save_keeps_server_move_state(tmp_path):
    _folder, bdir, paths = _setup(tmp_path)
    moved = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    page = {"1": {"choice": "cand:2", "sci": "Lantana camara", "applied": "fake", "moved": []},
            "2": {"choice": "skip", "applied": "fake"}, "3": "not a dict"}
    out = mover.merge_page_save(bdir, page)
    assert out["1"]["applied"] == moved["applied"] and out["1"]["moved"] == moved["moved"]
    assert out["1"]["sci"] == "Ficus hirta" and out["1"]["choice"] == "cand:0"
    assert out["2"] == {"choice": "skip"}
    assert "3" not in out
    assert read_decisions(bdir) == out
    assert mover.merge_page_save(bdir, {}) == out              # what is not mentioned stays
    # a page that is being closed sends only the groups it takes for not moved. #1 was moved back meanwhile: its choice stays
    mover.undo_group(bdir, 1)
    out = mover.merge_page_save(bdir, {"2": {"choice": "cand:1", "sci": "Lantana camara"}})
    assert out["1"]["choice"] == "cand:0" and out["1"]["sci"] == "Ficus hirta" and "applied" not in out["1"]
    assert out["2"] == {"choice": "cand:1", "sci": "Lantana camara"} and read_decisions(bdir) == out
    with pytest.raises(mover.MoveRefused):
        mover.merge_page_save(bdir, ["bad"])


def test_apply_uses_saved_decision_and_page_override(tmp_path):
    folder, bdir, _paths = _setup(tmp_path)
    write_decisions(bdir, {"1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}})
    d = mover.apply_group(bdir, "1", {"cn": "粗叶榕（改）", "applied": "ignored"}, resolver=R)
    assert os.path.dirname(d["moved"][0][1]) == str(folder / "Ficus hirta 粗叶榕（改）")


def test_plan_lists_targets(tmp_path):
    folder, _bdir, paths = _setup(tmp_path)
    group = {"photos": [{"path": p} for p in paths]}
    steps = mover.plan(group, {"choice": "cand:0", "sci": "Ficus hirta var. hirta", "cn": "粗叶榕"}, R, "{accepted} {cn}")
    assert steps == [(paths[0], str(folder / "Ficus hirta 粗叶榕")), (paths[1], str(folder / "Ficus hirta 粗叶榕"))]


def test_works_without_resolver(tmp_path):
    folder, bdir, _paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=None)
    assert os.path.dirname(d["moved"][0][1]) == str(folder / "Ficus hirta 粗叶榕")


def test_undo_keeps_record_when_a_file_stays_locked(tmp_path, monkeypatch, no_sleep):
    folder, bdir, paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": ""}, resolver=R)
    real = os.rename

    def locked(src, dst):
        if os.path.basename(src) == "IMG_2.jpg":
            raise OSError(0, "另一个程序正在使用此文件", src, 32)
        return real(src, dst)

    monkeypatch.setattr(mover.os, "rename", locked)
    with pytest.raises(PbiError) as ei:
        mover.undo_group(bdir, 1)
    assert ei.value.code == "MOVE_FAILED"
    left = read_decisions(bdir)["1"]
    assert left["applied"] and left["moved"] == [d["moved"][1]]            # IMG_2 still recorded
    assert _exists(paths[0]) and not _exists(paths[1])
    monkeypatch.setattr(mover.os, "rename", real)
    mover.undo_group(bdir, 1)                                              # later retry works
    assert all(_exists(p) for p in paths)


def test_undo_refuses_records_outside_the_batch_folder(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "X.jpg").write_bytes(b"x")
    write_decisions(bdir, {"1": {"choice": "cand:0", "sci": "Ficus hirta", "applied": "t",
                                 "moved": [[str(tmp_path / "X.jpg"), str(outside / "X.jpg")]]}})
    with pytest.raises(mover.MoveRefused, match="不在批次文件夹内"):
        mover.undo_group(bdir, 1)
    assert (outside / "X.jpg").exists() and not (tmp_path / "X.jpg").exists()
    assert read_decisions(bdir)["1"]["applied"] == "t"


# -- deleting photos -----------------------------------------------------------------------------------
@pytest.fixture
def bin_dir(tmp_path, monkeypatch):
    """A folder that stands in for the Windows Recycle Bin (the tests never fill the user's)."""
    d = tmp_path / "recycle_bin"
    d.mkdir()
    monkeypatch.setattr(mover.trash, "can_recycle", lambda p: True)
    monkeypatch.setattr(mover.trash, "recycle", lambda p: os.rename(p, d / os.path.basename(p)))
    return d


def test_delete_photo_goes_to_the_recycle_bin(tmp_path, bin_dir):
    folder, bdir, paths = _setup(tmp_path, names=("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"))
    write_decisions(bdir, {"1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}})
    before = (bdir / "results.json").read_bytes()
    d, where = mover.delete_photo(bdir, 1, paths[1])
    assert where == "bin" and d["deleted"] == [paths[1]] and "gone" not in d and d["choice"] == "cand:0"
    assert not _exists(paths[1]) and os.listdir(bin_dir) == ["IMG_2.jpg"]
    assert (bdir / "results.json").read_bytes() == before        # a run in progress saves it from memory
    assert mover.delete_photo(bdir, 1, paths[1]) == (d, "missing")            # twice is harmless
    # the page's next autosave neither loses nor invents a deletion
    out = mover.merge_page_save(bdir, {"1": {"choice": "cand:0", "sci": "Ficus hirta", "deleted": [paths[0]], "gone": True}})
    assert out["1"]["deleted"] == [paths[1]] and "gone" not in out["1"]
    assert mover.merge_page_save(bdir, {}) == {"1": {"choice": "cand:0", "sci": "Ficus hirta", "deleted": [paths[1]], "deleted_fp": d["deleted_fp"]}}
    # moving the group leaves the deleted photo out, and "撤销移动" keeps the record
    d = mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕", "deleted": []}, resolver=R)
    assert [os.path.basename(s) for s, _t in d["moved"]] == ["IMG_1.jpg", "IMG_3.jpg"]
    with pytest.raises(mover.MoveRefused, match="先撤销移动"):
        mover.delete_photo(bdir, 1, paths[0])
    d = mover.undo_group(bdir, 1)
    assert d["deleted"] == [paths[1]] and _exists(paths[0]) and _exists(paths[2])
    assert [r["action"] for r in _moves(bdir)][:1] == ["delete"] and _moves(bdir)[0]["to"] == "回收站"


def test_deleting_the_last_photo_finishes_the_group(tmp_path, bin_dir):
    _folder, bdir, paths = _setup(tmp_path)
    write_decisions(bdir, {"1": {"choice": "cand:0", "sci": "Ficus hirta"}})
    mover.delete_photo(bdir, 1, paths[0])
    d, _where = mover.delete_photo(bdir, 1, paths[1])
    assert d["gone"] is True and decision_state(d) == "deleted" and moved_group_ids(bdir) == {"1"}
    with pytest.raises(mover.MoveRefused, match="都已删除"):
        mover.apply_group(bdir, 1, resolver=R)


def test_delete_photo_that_is_already_gone_only_leaves_the_list(tmp_path, bin_dir):
    _folder, bdir, paths = _setup(tmp_path)
    os.remove(paths[0])
    d, where = mover.delete_photo(bdir, 1, paths[0])
    assert where == "missing" and d["deleted"] == [paths[0]] and os.listdir(bin_dir) == []


def test_delete_without_a_recycle_bin_keeps_the_photo_in_a_subfolder(tmp_path, monkeypatch):
    folder, bdir, paths = _setup(tmp_path)
    monkeypatch.setattr(mover.trash, "can_recycle", lambda p: False)
    monkeypatch.setattr(mover.trash, "recycle", lambda p: pytest.fail("Windows would destroy the photo here"))
    (folder / mover.KEEP_DIR).mkdir()
    (folder / mover.KEEP_DIR / "IMG_1.jpg").write_bytes(b"an earlier one")
    _d, where = mover.delete_photo(bdir, 1, paths[0])
    assert where == "folder" and not _exists(paths[0])
    assert (folder / mover.KEEP_DIR / "IMG_1_1.jpg").read_bytes() == b"IMG_1.jpg"
    assert (folder / mover.KEEP_DIR / "IMG_1.jpg").read_bytes() == b"an earlier one"


def test_delete_refuses_foreign_paths_and_reports_a_locked_photo(tmp_path, bin_dir, monkeypatch, no_sleep):
    folder, bdir, paths = _setup(tmp_path)
    other = folder / "OTHER.jpg"
    other.write_bytes(b"x")
    outside = tmp_path / "X.jpg"
    outside.write_bytes(b"x")
    for gid, path in ((1, str(other)), (1, str(outside)), (7, paths[0])):
        with pytest.raises(mover.MoveRefused):
            mover.delete_photo(bdir, gid, path)
    res = {"schema": 2, "folder": str(folder), "groups": [{"id": 1, "photos": [{"path": str(outside)}]}]}
    write_json(bdir / "results.json", res)
    with pytest.raises(mover.MoveRefused, match="不在批次文件夹内"):      # listed, but outside the folder
        mover.delete_photo(bdir, 1, str(outside))
    assert other.exists() and outside.exists() and not (bdir / "decisions.json").exists()

    _setup(tmp_path)

    def busy(p):
        raise OSError(0, "in use", p, 32)
    monkeypatch.setattr(mover.trash, "recycle", busy)
    with pytest.raises(PbiError) as ei:
        mover.delete_photo(bdir, 1, paths[0])
    assert ei.value.code == "MOVE_FAILED" and "无法删除 IMG_1.jpg" in ei.value.message
    assert no_sleep == list(mover.MOVE_RETRY_DELAYS) and _exists(paths[0]) and read_decisions(bdir) == {}


def test_photos_restored_from_the_bin_come_back(tmp_path, bin_dir):
    from florasort.imaging import fingerprint
    folder, bdir, paths = _setup(tmp_path)
    write_json(bdir / "results.json", {"schema": 2, "folder": str(folder), "groups": [
        {"id": 1, "photos": [{"path": p, "fp": fingerprint(p)} for p in paths], "candidates": []}]})
    for p in paths:
        mover.delete_photo(bdir, 1, p)
    assert mover.restore_deleted(bdir) is False                    # nothing back yet
    os.rename(bin_dir / "IMG_1.jpg", paths[0])
    Path(paths[1]).write_bytes(b"another photo of the same name")
    assert mover.restore_deleted(bdir) is True
    d = read_decisions(bdir)["1"]
    assert d["deleted"] == [paths[1]] and "gone" not in d
    assert _moves(bdir)[-1]["action"] == "restore" and _moves(bdir)[-1]["to"] == paths[0]
    assert mover.restore_deleted(bdir) is False


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_can_recycle_says_no_where_windows_would_destroy_the_file(tmp_path, monkeypatch):
    p = str(tmp_path / "a.jpg")
    assert trash.can_recycle("C:\\" + "x" * 260) is False and trash.can_recycle(r"\\server\share\a.jpg") is False
    monkeypatch.setattr(trash, "_dword", lambda key, name: 0)
    usable = trash.can_recycle(p)                                   # False on a CI runner without a fixed drive
    monkeypatch.setattr(trash, "_dword", lambda key, name: int(name == "NukeOnDelete"))
    assert trash.can_recycle(p) is False                            # the bin of this volume is switched off
    monkeypatch.setattr(trash, "_dword", lambda key, name: int(name == "NoRecycleFiles"))
    assert trash.can_recycle(p) is False
    assert usable in (True, False)


@pytest.mark.skipif(os.name != "nt" or not os.environ.get("PBI_TEST_RECYCLE"),
                    reason="puts a small file into the real Recycle Bin (set PBI_TEST_RECYCLE=1)")
def test_recycle_for_real(tmp_path):
    p = tmp_path / "pbi_test_回收站 1.jpg"
    p.write_bytes(b"x")
    assert trash.can_recycle(str(p))
    trash.recycle(str(p))
    assert not p.exists()


def _with_fps(bdir, folder, paths, time="2021-08-30 10:00:00"):
    from florasort.imaging import fingerprint
    write_json(bdir / "results.json", {"schema": 2, "folder": str(folder), "groups": [
        {"id": 1, "photos": [{"path": p, "fp": fingerprint(p), "time": time} for p in paths], "candidates": []}]})


def test_undo_keeps_the_record_when_the_old_name_is_taken(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    Path(paths[0]).write_bytes(b"another plant")
    with pytest.raises(mover.MoveRefused, match="IMG_1.jpg.*没有移回"):
        mover.undo_group(bdir, 1)
    d = read_decisions(bdir)["1"]
    assert d["applied"] and [s for s, _ in d["moved"]] == [paths[0]] and _exists(paths[1])
    assert Path(paths[0]).read_bytes() == b"another plant"
    os.rename(paths[0], folder / "new.jpg")
    d = mover.undo_group(bdir, 1)
    assert "applied" not in d and Path(paths[0]).read_bytes() == b"IMG_1.jpg"
    # a photo that is in neither place any more does not keep the group from being undone
    mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}, resolver=R)
    os.remove(folder / "Ficus hirta 粗叶榕" / "IMG_2.jpg")
    assert "applied" not in mover.undo_group(bdir, 1) and _exists(paths[0])


def test_a_busy_decisions_file_is_not_an_empty_one(tmp_path, bin_dir, monkeypatch):
    from florasort import batches
    _folder, bdir, paths = _setup(tmp_path)
    before = {"1": {"choice": "cand:0", "sci": "Ficus hirta"}, "2": {"applied": "2026-12-22 10:00:00", "moved": [["a", "b"]]}}
    write_decisions(bdir, before)
    busy, real = {"left": 2}, open

    def fake_open(path, *a, **kw):
        if str(path).endswith("decisions.json") and busy["left"]:
            busy["left"] -= 1
            raise PermissionError(13, "in use", str(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(batches, "open", fake_open, raising=False)
    monkeypatch.setattr(batches.time, "sleep", lambda s: None)
    assert read_decisions(bdir) == before                           # tried again
    busy["left"] = 99
    for step in (lambda: mover.delete_photo(bdir, 1, paths[0]), lambda: mover.merge_page_save(bdir, {}),
                 lambda: mover.apply_group(bdir, 1, resolver=R), lambda: mover.undo_group(bdir, 2)):
        with pytest.raises(PbiError, match="暂时读不出来"):
            step()
    busy["left"] = 0
    assert read_decisions(bdir) == before and _exists(paths[0]) and os.listdir(bin_dir) == []


def test_moves_csv_open_in_excel_fails_nothing(tmp_path, bin_dir, monkeypatch):
    _folder, bdir, paths = _setup(tmp_path, names=("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"))
    real = open

    def fake_open(path, *a, **kw):
        if str(path).endswith("moves.csv"):
            raise PermissionError(13, "in use", str(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(mover, "open", fake_open, raising=False)
    assert mover.delete_photo(bdir, 1, paths[2])[1] == "bin"
    mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
    d = mover.undo_group(bdir, 1)
    assert "applied" not in d and read_decisions(bdir)["1"] == d and _exists(paths[0]) and _exists(paths[1])
    rows = "".join(p.read_text(encoding="utf-8-sig") for p in bdir.glob("moves-*.csv"))
    assert not (bdir / "moves.csv").exists() and [rows.count(f",{a},") for a in ("delete", "move", "undo")] == [1, 2, 2]


def test_restored_photo_and_a_moved_group(tmp_path, bin_dir):
    choice = {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}
    folder, bdir, paths = _setup(tmp_path)
    _with_fps(bdir, folder, paths)
    mover.delete_photo(bdir, 1, paths[0])
    os.rename(bin_dir / "IMG_1.jpg", paths[0])                      # restored before the group is confirmed
    d = mover.apply_group(bdir, 1, choice, resolver=R)
    assert len(d["moved"]) == 2 and "deleted" not in d
    mover.undo_group(bdir, 1)

    mover.delete_photo(bdir, 1, paths[0])
    mover.apply_group(bdir, 1, choice, resolver=R)
    os.rename(bin_dir / "IMG_1.jpg", paths[0])                      # restored after: not a moved photo
    assert mover.restore_deleted(bdir) is False and read_decisions(bdir)["1"]["deleted"] == [paths[0]]
    mover.undo_group(bdir, 1)
    assert mover.restore_deleted(bdir) is True


def _jpeg(path, colour, when):
    from PIL import Image
    ex = Image.Exif()
    ex.get_ifd(0x8769)[0x9003] = when
    Image.new("RGB", (32, 32), colour).save(path, exif=ex)


def test_delete_refuses_another_photo_but_not_an_edited_one(tmp_path, bin_dir):
    folder, bdir, paths = _setup(tmp_path)
    _jpeg(paths[0], "green", "2021:08:30 10:00:00")
    _with_fps(bdir, folder, paths)
    _jpeg(paths[0], "red", "2021:09:01 08:00:00")                   # the camera used the name again
    with pytest.raises(mover.MoveRefused, match="另一张照片"):
        mover.delete_photo(bdir, 1, paths[0])
    assert _exists(paths[0]) and os.listdir(bin_dir) == []
    _jpeg(paths[0], "blue", "2021:08:30 10:00:00")                  # the same photo, edited
    assert mover.delete_photo(bdir, 1, paths[0])[1] == "bin"
    os.rename(bin_dir / "IMG_1.jpg", paths[0])
    assert mover.restore_deleted(bdir) is True                      # known by what was deleted
    assert "deleted_fp" not in read_decisions(bdir)["1"]


def test_deleting_an_online_only_photo_names_the_right_bin(tmp_path, bin_dir, monkeypatch):
    _folder, bdir, paths = _setup(tmp_path)
    monkeypatch.setattr(mover, "is_cloud_only", lambda p: True)
    monkeypatch.setattr("florasort.imaging.fingerprint", lambda p: pytest.fail("must not be downloaded"))
    d, where = mover.delete_photo(bdir, 1, paths[0])
    assert where == "cloud" and "deleted_fp" not in d and "OneDrive" in _moves(bdir)[-1]["to"]


CHOICE = {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}


def _unwritable(monkeypatch):
    """decisions.json can be read but not replaced (full disk, another program holds it)."""
    def fail(batch_dir, decisions):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(mover, "write_decisions", fail)


def test_a_move_that_cannot_be_recorded_is_taken_back(tmp_path, bin_dir, monkeypatch):
    folder, bdir, paths = _setup(tmp_path, names=("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"))
    with monkeypatch.context() as m:
        _unwritable(m)
        with pytest.raises(mover.MoveError, match="写不进去.*照片没有移动"):
            mover.apply_group(bdir, 1, CHOICE, resolver=R)
        assert all(_exists(p) for p in paths) and not (folder / "Ficus hirta 粗叶榕").exists()
        assert [r["action"] for r in _moves(bdir)] == ["move"] * 3 + ["undo"] * 3
        with pytest.raises(mover.MoveError, match="已经删除，但.*写不进去"):
            mover.delete_photo(bdir, 1, paths[2])
        assert _moves(bdir)[-1]["action"] == "delete" and read_decisions(bdir) == {}
    assert mover.delete_photo(bdir, 1, paths[2])[1] == "missing"
    mover.apply_group(bdir, 1, CHOICE, resolver=R)
    with monkeypatch.context() as m:
        _unwritable(m)
        with pytest.raises(mover.MoveError, match="已移回，但.*写不进去"):
            mover.undo_group(bdir, 1)
    assert _exists(paths[0]) and "applied" in read_decisions(bdir)["1"]
    assert "applied" not in mover.undo_group(bdir, 1)                # once more settles it


def test_undo_refuses_when_the_photos_cannot_be_found(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    mover.apply_group(bdir, 1, CHOICE, resolver=R)
    before = read_decisions(bdir)
    away = folder.with_name("unplugged")
    os.rename(folder, away)
    with pytest.raises(mover.MoveRefused, match="打不开"):
        mover.undo_group(bdir, 1)
    os.rename(away, folder)
    os.rename(folder / "Ficus hirta 粗叶榕", folder / "粗叶榕")         # renamed by hand
    with pytest.raises(mover.MoveRefused, match="找不到这组照片"):
        mover.undo_group(bdir, 1)
    assert read_decisions(bdir) == before
    os.rename(folder / "粗叶榕", folder / "Ficus hirta 粗叶榕")
    mover.undo_group(bdir, 1)
    assert all(_exists(p) for p in paths)


def test_another_photo_under_the_old_name_of_a_moved_one(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    _with_fps(bdir, folder, paths)
    d = mover.apply_group(bdir, 1, CHOICE, resolver=R)
    now = dict(d["moved"])
    assert mover.reused_names(bdir) == []
    Path(paths[0]).write_bytes(b"another plant")
    assert mover.reused_names(bdir) == [paths[0]]
    assert mover.current_path(bdir, paths[0], 1) == now[paths[0]] and mover.current_path(bdir, paths[0]) == paths[0]
    assert mover.current_path(bdir, paths[1]) == now[paths[1]]


def test_old_name_reused_after_the_species_folder_was_filed_away(tmp_path):
    folder, bdir, paths = _setup(tmp_path)
    for p in paths:
        _jpeg(p, "green", "2021:08:30 10:00:00")
    _with_fps(bdir, folder, paths)
    d = mover.apply_group(bdir, 1, CHOICE, resolver=R)
    os.rename(folder / "Ficus hirta 粗叶榕", tmp_path / "archive")
    before = read_decisions(bdir)
    _jpeg(paths[0], "red", "2021:09:01 08:00:00")                   # another plant, same camera counter
    assert mover.reused_names(bdir) == [paths[0]]
    assert mover.current_path(bdir, paths[0], 1) == d["moved"][0][1]        # not the other plant's photo
    with pytest.raises(mover.MoveRefused, match="找不到这组照片"):
        mover.undo_group(bdir, 1)
    assert read_decisions(bdir) == before
    os.remove(paths[0])
    _jpeg(paths[0], "blue", "2021:08:30 10:00:00")                  # the photo itself, put back and edited
    assert mover.reused_names(bdir) == [] and mover.current_path(bdir, paths[0], 1) == paths[0]
    assert "applied" not in mover.undo_group(bdir, 1)


# -- RAW files go along ------------------------------------------------------------------------------------
def _raw(folder: Path, *names: str) -> None:
    for n in names:
        (folder / n).parent.mkdir(exist_ok=True)
        (folder / n).write_bytes(n.encode())


def _tree(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


HIRTA = {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}


def test_raw_files_move_and_come_back(tmp_path):
    folder, bdir, paths = _setup(tmp_path, ("P1.JPG", "P2.JPG", "P3.JPG"))
    _raw(folder, "p1.ORF", "RAW/P2.RW2", "RAW/P3.RW2", "RAW/P9.RW2", "P1.txt", "P10.NEF")
    before = _tree(folder)
    mover.aside_photo(bdir, 1, paths[2])
    d = mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert len(d["moved"]) == 2 and len(d["raw"]) == 2
    s = "Ficus hirta 粗叶榕"
    assert _tree(folder) == sorted(["P3.JPG", "P1.txt", "P10.NEF", r"RAW\P3.RW2", r"RAW\P9.RW2", s + r"\P1.JPG",
                                    s + r"\P1.ORF", s + r"\P2.JPG", s + r"\RAW\P2.RW2"])
    assert len([r for r in _moves(bdir) if r["action"] == "move"]) == 4
    assert mover.merge_page_save(bdir, {"1": HIRTA})["1"]["raw"] == d["raw"]       # the page cannot drop it
    d = mover.undo_group(bdir, 1)
    assert "raw" not in d and "moved" not in d
    assert [x.lower() for x in _tree(folder)] == [x.lower() for x in before] and not (folder / s).exists()


def test_photo_and_raw_get_the_same_number(tmp_path):
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG",))
    s = folder / "Ficus hirta 粗叶榕"
    s.mkdir()
    (s / "P1.ORF").write_bytes(b"another")
    _raw(folder, "P1.ORF")
    d = mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert sorted(os.listdir(s)) == ["P1.ORF", "P1_1.JPG", "P1_1.ORF"] and (s / "P1.ORF").read_bytes() == b"another"
    assert [os.path.basename(b) for _, b in d["moved"] + d["raw"]] == ["P1_1.JPG", "P1_1.ORF"]
    mover.undo_group(bdir, 1)
    assert _tree(folder) == sorted(["P1.JPG", "P1.ORF", r"Ficus hirta 粗叶榕\P1.ORF"])


def test_locked_raw_takes_the_whole_group_back(tmp_path, monkeypatch):
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG", "P2.JPG"))
    _raw(folder, "RAW/P1.ORF", "RAW/P2.ORF")
    before, real = _tree(folder), os.rename

    def rename(a, b):
        if str(a).endswith("P2.ORF") and "Ficus" not in str(a):
            raise PermissionError(13, "in use")
        real(a, b)

    monkeypatch.setattr(mover.os, "rename", rename)
    with pytest.raises(mover.MoveError):
        mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert _tree(folder) == before and "applied" not in (read_decisions(bdir).get("1") or {})


def test_undo_keeps_the_record_of_a_raw_whose_place_is_taken(tmp_path):
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG",))
    _raw(folder, "P1.ORF")
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    _raw(folder, "P1.ORF")                               # another file under the old name
    with pytest.raises(mover.MoveRefused, match="P1.ORF"):
        mover.undo_group(bdir, 1)
    d = read_decisions(bdir)["1"]
    assert d["applied"] and d["moved"] == [] and len(d["raw"]) == 1 and (folder / "P1.JPG").exists()
    (folder / "P1.ORF").unlink()
    d = mover.undo_group(bdir, 1)
    assert "raw" not in d and _tree(folder) == ["P1.JPG", "P1.ORF"]


def test_raw_folder_removed_after_the_move_is_made_again(tmp_path):
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG",))
    _raw(folder, "RAW/P1.ORF")
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    (folder / "RAW").rmdir()
    mover.undo_group(bdir, 1)
    assert _tree(folder) == ["P1.JPG", r"RAW\P1.ORF"]


def test_nothing_is_left_behind_when_the_raw_is_locked(tmp_path, monkeypatch):
    """A failed move leaves no empty folders; an undo in two steps neither."""
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG",))
    _raw(folder, "RAW/P1.ORF")
    real, locked = os.rename, []

    def rename(a, b):
        if locked and str(a).endswith("ORF"):
            raise PermissionError(13, "in use")
        real(a, b)

    monkeypatch.setattr(mover.os, "rename", rename)
    locked.append(1)
    with pytest.raises(mover.MoveError):
        mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert sorted(os.listdir(folder)) == ["P1.JPG", "RAW"]
    locked.clear()
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    locked.append(1)
    with pytest.raises(mover.MoveError):
        mover.undo_group(bdir, 1)
    locked.clear()
    d = read_decisions(bdir)["1"]
    assert d["moved"] == [] and len(d["raw"]) == 1
    mover.undo_group(bdir, 1)
    assert sorted(os.listdir(folder)) == ["P1.JPG", "RAW"] and _tree(folder) == ["P1.JPG", "RAW\\P1.ORF"]


@pytest.mark.parametrize("away", ["renamed", "deleted"])
def test_undo_ends_when_the_last_raw_is_gone(tmp_path, away):
    """The photos are back already: a RAW taken away by hand must not keep the group moved for ever."""
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG",))
    _raw(folder, "P1.ORF")
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    _raw(folder, "P1.ORF")
    with pytest.raises(mover.MoveRefused):
        mover.undo_group(bdir, 1)
    (folder / "P1.ORF").unlink()
    s = folder / "Ficus hirta 粗叶榕"
    if away == "renamed":
        s.rename(folder / "done")
    else:
        (s / "P1.ORF").unlink()
    d = mover.undo_group(bdir, 1)
    assert d["raw_lost"] == ["P1.ORF"] and "applied" not in d
    stored = read_decisions(bdir)["1"]
    assert "raw_lost" not in stored and "raw" not in stored and stored["choice"] == "cand:0"


def test_undo_that_stops_names_the_missing_raw_and_not_the_returned_one(tmp_path, monkeypatch):
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG", "P2.JPG"))
    _raw(folder, "P1.ORF", "P2.ORF")
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    s = folder / "Ficus hirta 粗叶榕"
    (s / "P1.ORF").unlink()
    _raw(folder, "P2.ORF")
    with pytest.raises(mover.MoveRefused, match=r"P2\.ORF.*另有 1 个 RAW.*P1\.ORF"):
        mover.undo_group(bdir, 1)
    (folder / "P2.ORF").unlink()
    (s / "P2.ORF").rename(folder / "P2.ORF")                  # put back by hand
    assert "raw_lost" not in mover.undo_group(bdir, 1)


@pytest.mark.parametrize("fail", ["first", "second", "raw", "record"])
def test_an_empty_species_folder_of_the_user_stays_after_a_failed_move(tmp_path, monkeypatch, fail):
    folder, bdir, _ = _setup(tmp_path, ("P1.JPG", "P2.JPG"))
    _raw(folder, "RAW/P1.ORF")
    s = folder / "Ficus hirta 粗叶榕"
    s.mkdir()
    real, busy = os.rename, {"first": "P1.JPG", "second": "P2.JPG", "raw": "P1.ORF", "record": "-"}[fail]

    def rename(a, b):
        if str(a).endswith(busy):
            raise PermissionError(13, "in use")
        real(a, b)

    monkeypatch.setattr(mover.os, "rename", rename)
    if fail == "record":
        monkeypatch.setattr(mover, "write_decisions", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
    with pytest.raises(mover.MoveError):
        mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert s.is_dir() and not os.listdir(s) and _tree(folder) == ["P1.JPG", "P2.JPG", "RAW\\P1.ORF"]


def test_raw_format_among_the_photo_formats(tmp_path):
    """photo_exts can hold .dng: such a photo is not its own RAW, nor that of another photo."""
    folder, bdir, paths = _setup(tmp_path, ("P1.dng", "P2.JPG", "P2.dng"))
    mover.aside_photo(bdir, 1, paths[2])
    d = mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert len(d["moved"]) == 2 and "raw" not in d and (folder / "P2.dng").exists()
    mover.undo_group(bdir, 1)
    assert _tree(folder) == ["P1.dng", "P2.JPG", "P2.dng"]


# -- photos out of a group and into another ------------------------------------------------------------------
def _two(tmp_path, a=("A1.JPG", "A2.JPG", "X.JPG"), b=("B1.JPG",)):
    """Groups 1 and 2; X.JPG in group 1 belongs to group 2."""
    folder, bdir, paths = _setup(tmp_path, (*a, *b))
    e = [{"path": p, "fp": "f" + os.path.basename(p), "thumb": "", "time": f"2021-08-30 10:00:0{i}"} for i, p in enumerate(paths)]
    write_json(bdir / "results.json", {"schema": 2, "folder": str(folder), "groups": [
        {"id": 1, "photos": e[:len(a)], "candidates": []}, {"id": 2, "photos": e[len(a):], "candidates": []}]})
    return folder, bdir, paths


def _now(bdir) -> dict:
    """{group: photo names now, "aside": …} as every part of the app sees it."""
    groups, dec = mover.load_groups(bdir), read_decisions(bdir)
    out = {gid: [os.path.basename(p["path"]) for p in batches.members(g, dec.get(gid))] for gid, g in groups.items()}
    return {**out, "aside": [os.path.basename(p["path"]) for p in batches.aside_photos(groups.values(), dec)]}


FIGO = {"choice": "other", "sci": "Lantana camara", "cn": "马缨丹"}


def test_photo_goes_to_another_group_and_back(tmp_path):
    folder, bdir, paths = _two(tmp_path)
    x = paths[2]
    mover.aside_photo(bdir, 1, x)
    assert _now(bdir) == {"1": ["A1.JPG", "A2.JPG"], "2": ["B1.JPG"], "aside": ["X.JPG"]} and _exists(x)
    with pytest.raises(mover.MoveRefused):
        mover.aside_photo(bdir, 1, x)                       # not in the group any more
    mover.assign_photo(bdir, 2, x)
    assert _now(bdir) == {"1": ["A1.JPG", "A2.JPG"], "2": ["B1.JPG", "X.JPG"], "aside": []}
    with pytest.raises(mover.MoveRefused):
        mover.assign_photo(bdir, 1, x)                      # only from the ones set aside
    # both groups are moved and come back; the photo stays in its new group
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    mover.apply_group(bdir, 2, FIGO, resolver=R)
    assert _tree(folder) == ["Ficus hirta 粗叶榕\\A1.JPG", "Ficus hirta 粗叶榕\\A2.JPG", "Lantana camara 马缨丹\\B1.JPG",
                             "Lantana camara 马缨丹\\X.JPG"]
    assert mover.current_path(bdir, x, 2) == mover.current_path(bdir, x) != x
    with pytest.raises(mover.MoveRefused, match="先撤销移动"):
        mover.aside_photo(bdir, 2, x)
    mover.undo_group(bdir, 2)
    mover.undo_group(bdir, 1)
    assert _tree(folder) == ["A1.JPG", "A2.JPG", "B1.JPG", "X.JPG"] and _now(bdir)["2"] == ["B1.JPG", "X.JPG"]
    mover.aside_photo(bdir, 2, x)
    d = mover.assign_photo(bdir, 1, x)                      # back home: no trace left
    assert d["exclude"] == [] and _now(bdir) == {"1": ["A1.JPG", "A2.JPG", "X.JPG"], "2": ["B1.JPG"], "aside": []}
    assert not read_decisions(bdir)["2"].get("added")


def test_group_without_photos_leaves_the_list_until_one_comes_back(tmp_path):
    _folder, bdir, paths = _two(tmp_path)
    d = mover.aside_photo(bdir, 2, paths[3])
    assert d["gone"] is True and moved_group_ids(bdir) == {"2"}
    s = batches.summarize("b", mover._load_results(bdir), read_decisions(bdir))
    assert (s["groups"], s["photos"], s["aside"]) == (1, 4, 1)
    assert "gone" not in mover.assign_photo(bdir, 2, paths[3]) and moved_group_ids(bdir) == set()
    # decisions of an earlier version: every photo "不是这株", without the mark
    write_decisions(bdir, {"2": {"exclude": [paths[3]]}, "1": {"choice": "skip"}})
    assert mover.restore_deleted(bdir) is True and read_decisions(bdir)["2"]["gone"] is True
    assert mover.restore_deleted(bdir) is False and read_decisions(bdir)["1"] == {"choice": "skip"}


def test_photo_put_into_a_moved_group_is_moved_at_once(tmp_path, monkeypatch):
    folder, bdir, paths = _two(tmp_path)
    _raw(folder, "RAW/X.ORF")
    mover.aside_photo(bdir, 1, paths[2])
    mover.apply_group(bdir, 2, FIGO, resolver=R)
    real, before = os.rename, _tree(folder)

    def locked(a, b):
        if str(a).endswith("X.ORF"):
            raise PermissionError(13, "in use")
        real(a, b)
    monkeypatch.setattr(mover.os, "rename", locked)
    with pytest.raises(mover.MoveError, match="X.ORF"):
        mover.assign_photo(bdir, 2, paths[2])
    assert _tree(folder) == before and _now(bdir)["aside"] == ["X.JPG"]
    assert not (folder / "Lantana camara 马缨丹" / "RAW").exists()
    monkeypatch.setattr(mover.os, "rename", real)
    d = mover.assign_photo(bdir, 2, paths[2])
    assert len(d["moved"]) == 2 and len(d["raw"]) == 1
    assert _tree(folder) == ["A1.JPG", "A2.JPG", "Lantana camara 马缨丹\\B1.JPG", "Lantana camara 马缨丹\\RAW\\X.ORF",
                             "Lantana camara 马缨丹\\X.JPG"]
    mover.undo_group(bdir, 2)
    assert _tree(folder) == ["A1.JPG", "A2.JPG", "B1.JPG", "RAW\\X.ORF", "X.JPG"] and _now(bdir)["2"] == ["B1.JPG", "X.JPG"]
    # its species folder was filed away: refused, nothing changes
    mover.aside_photo(bdir, 2, paths[2])
    mover.apply_group(bdir, 2, FIGO, resolver=R)
    (folder / "Lantana camara 马缨丹").rename(tmp_path / "archive")
    with pytest.raises(mover.MoveRefused, match="找不到它的物种文件夹"):
        mover.assign_photo(bdir, 2, paths[2])
    assert _now(bdir)["aside"] == ["X.JPG"] and _exists(paths[2])


def test_assignment_that_cannot_be_recorded_is_taken_back(tmp_path, monkeypatch):
    folder, bdir, paths = _two(tmp_path)
    mover.aside_photo(bdir, 1, paths[2])
    mover.apply_group(bdir, 2, FIGO, resolver=R)
    before = _tree(folder)
    monkeypatch.setattr(mover, "write_decisions", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
    with pytest.raises(mover.MoveError, match="没有归入"):
        mover.assign_photo(bdir, 2, paths[2])
    with pytest.raises(mover.MoveError, match="没有移出"):
        mover.aside_photo(bdir, 1, paths[0])
    assert _tree(folder) == before and _now(bdir)["aside"] == ["X.JPG"]


def test_deleting_photos_that_were_moved_between_groups(tmp_path, bin_dir):
    folder, bdir, paths = _two(tmp_path)
    x = paths[2]
    mover.aside_photo(bdir, 1, x)
    mover.assign_photo(bdir, 2, x)
    with pytest.raises(mover.MoveRefused, match="没有这张照片"):
        mover.delete_photo(bdir, 1, x)
    d, where = mover.delete_photo(bdir, 2, x)
    assert where == "bin" and not d.get("added") and _now(bdir) == {"1": ["A1.JPG", "A2.JPG"], "2": ["B1.JPG"], "aside": []}
    (Path(bin_dir) / "X.JPG").rename(x)                     # restored: it waits among the ones set aside
    results = mover._load_results(bdir)
    results["groups"][0]["photos"][2]["fp"] = ""
    write_json(bdir / "results.json", results)
    write_decisions(bdir, {k: {**v, "deleted_fp": {}} for k, v in read_decisions(bdir).items()})
    assert mover.restore_deleted(bdir) and _now(bdir)["aside"] == ["X.JPG"]
    # one that is set aside can be deleted although its group has been moved
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    with pytest.raises(mover.MoveRefused, match="先撤销移动"):
        mover.delete_photo(bdir, 1, paths[0])
    assert mover.delete_photo(bdir, 1, x)[1] == "bin" and _now(bdir)["aside"] == []


def test_random_regrouping_keeps_every_photo_in_one_place(tmp_path):
    """Whatever is done, each photo is in exactly one group or set aside, and a full undo restores the files."""
    import random
    rng = random.Random(5)
    folder, bdir, paths = _two(tmp_path, a=("A1.JPG", "A2.JPG", "X.JPG", "Y.JPG"), b=("B1.JPG", "B2.JPG"))
    _raw(folder, "X.ORF", "RAW/B2.ORF")
    names, start = sorted(os.path.basename(p) for p in paths), _tree(folder)
    for step in range(250):
        gid, path = str(rng.randint(1, 2)), rng.choice(paths)
        do = rng.choice(["aside", "assign", "assign", "apply", "undo", "save"])
        try:
            if do == "aside":
                mover.aside_photo(bdir, gid, path)
            elif do == "assign":
                mover.assign_photo(bdir, gid, path)
            elif do == "apply":
                mover.apply_group(bdir, gid, HIRTA if gid == "1" else FIGO, resolver=R)
            elif do == "undo":
                mover.undo_group(bdir, gid)
            else:
                mover.merge_page_save(bdir, {gid: {"choice": "skip", "exclude": [path], "added": [{"path": path}]}} if step % 2 else {})
        except mover.MoveRefused:
            pass
        now = _now(bdir)
        assert sorted(sum(now.values(), [])) == names, (step, do, now)
        assert all(_exists(mover.current_path(bdir, p)) for p in paths)
    for gid in "12":
        if (read_decisions(bdir).get(gid) or {}).get("applied"):
            mover.undo_group(bdir, gid)
    assert _tree(folder) == start


def _again(bdir, gid, *photos):
    """The photos that are set aside become group gid, as a run does it."""
    res = mover._load_results(bdir)
    res["groups"].append({"id": gid, "photos": [{"path": p, "fp": fp, "thumb": "", "time": "2021-08-30 12:00:00"} for p, fp in photos],
                          "candidates": []})
    write_json(bdir / "results.json", res)


def test_photo_that_came_back_from_a_later_group_can_be_deleted(tmp_path, bin_dir):
    """X: group 1 -> identified anew as group 5 -> back into group 1 -> deleted there."""
    _folder, bdir, paths = _two(tmp_path)
    x = paths[2]
    mover.aside_photo(bdir, 1, x)
    _again(bdir, 5, (x, "fX.JPG"))
    mover.aside_photo(bdir, 5, x)
    mover.assign_photo(bdir, 1, x)
    assert _now(bdir) == {"1": ["A1.JPG", "A2.JPG", "X.JPG"], "2": ["B1.JPG"], "5": [], "aside": []}
    assert mover.delete_photo(bdir, 1, x)[1] == "bin"
    assert _now(bdir) == {"1": ["A1.JPG", "A2.JPG"], "2": ["B1.JPG"], "5": [], "aside": []}
    s = batches.summarize("b", mover._load_results(bdir), read_decisions(bdir))
    assert (s["groups"], s["photos"], s["aside"]) == (2, 3, 0)


def test_photo_with_the_name_of_a_deleted_one_joins_its_group(tmp_path, bin_dir):
    """Group 1 still lists the deleted photo: the other one must show up there as itself."""
    folder, bdir, paths = _two(tmp_path)
    x = paths[2]
    mover.delete_photo(bdir, 1, x)
    Path(x).write_bytes(b"another plant")
    _again(bdir, 5, (x, "other"))
    mover.aside_photo(bdir, 5, x)
    d = mover.assign_photo(bdir, 1, x)
    now = batches.members(mover.load_groups(bdir)["1"], d)
    assert [p["fp"] for p in now if p["path"] == x] == ["other"] and _now(bdir)["aside"] == []
    mover.apply_group(bdir, 1, HIRTA, resolver=R)
    assert (folder / "Ficus hirta 粗叶榕" / "X.JPG").read_bytes() == b"another plant"
    mover.undo_group(bdir, 1)
    mover.aside_photo(bdir, 1, x)
    assert _now(bdir)["aside"] == ["X.JPG"] and _now(bdir)["1"] == ["A1.JPG", "A2.JPG"]


def test_assignment_that_gets_stuck_halfway_can_be_undone(tmp_path, monkeypatch):
    """The RAW is locked, and the photo cannot go back either: it is on record as moved."""
    folder, bdir, paths = _two(tmp_path)
    _raw(folder, "X.ORF")
    mover.aside_photo(bdir, 1, paths[2])
    mover.apply_group(bdir, 2, FIGO, resolver=R)
    real = os.rename

    def rename(a, b):
        if str(a).endswith("X.ORF") or (str(a).endswith("X.JPG") and "Lantana" in str(a)):
            raise PermissionError(13, "in use")
        real(a, b)
    monkeypatch.setattr(mover.os, "rename", rename)
    with pytest.raises(mover.MoveError, match="撤销移动"):
        mover.assign_photo(bdir, 2, paths[2])
    monkeypatch.setattr(mover.os, "rename", real)
    assert _now(bdir)["2"] == ["B1.JPG", "X.JPG"] and _now(bdir)["aside"] == []
    mover.undo_group(bdir, 2)
    assert _tree(folder) == ["A1.JPG", "A2.JPG", "B1.JPG", "X.JPG", "X.ORF"]


def test_restored_photo_stays_with_the_run_that_found_it(tmp_path, bin_dir):
    _folder, bdir, paths = _two(tmp_path)
    mover.delete_photo(bdir, 1, paths[0])
    (Path(bin_dir) / "A1.JPG").rename(paths[0])
    write_decisions(bdir, {"1": {k: v for k, v in read_decisions(bdir)["1"].items() if k != "deleted_fp"}})
    res = mover._load_results(bdir)
    res["groups"][0]["photos"][0]["fp"] = ""
    write_json(bdir / "results.json", res)
    mover.claim(bdir, [paths[0]])
    assert mover.restore_deleted(bdir) is False
    mover.claim(bdir, [])
    assert mover.restore_deleted(bdir) is True and "A1.JPG" in _now(bdir)["1"]


def test_photo_that_came_back_as_a_new_one_counts_as_taken_out(tmp_path, bin_dir):
    """Deleted in group 1, restored, identified as group 5: group 1's old record says nothing about it."""
    _folder, bdir, paths = _two(tmp_path)
    x = paths[2]
    mover.delete_photo(bdir, 1, x)
    (Path(bin_dir) / "X.JPG").rename(x)
    _again(bdir, 5, (x, "fX.JPG"), (paths[3], "fB1.JPG"))
    d = mover.aside_photo(bdir, 5, x)
    groups = mover.load_groups(bdir)
    gone = batches.deleted_fps(groups.values(), read_decisions(bdir))
    assert gone == set() and batches.photos_changed(groups["5"], d, gone)


# -- whole groups into another one (assign_photo take=True) --------------------------------------------------
def test_photos_of_another_group_are_taken_only_when_asked(tmp_path):
    folder, bdir, paths = _two(tmp_path)
    before = read_decisions(bdir)
    with pytest.raises(mover.MoveRefused, match="重新加载"):
        mover.assign_photo(bdir, 2, paths[0])                      # a page that is out of date
    assert read_decisions(bdir) == before
    for p in paths[:3]:
        mover.assign_photo(bdir, 2, p, take=True)
    assert _now(bdir) == {"1": [], "2": ["B1.JPG", "A1.JPG", "A2.JPG", "X.JPG"], "aside": []} and read_decisions(bdir)["1"]["gone"]
    d = mover.apply_group(bdir, 2, FIGO, resolver=R)
    assert len(d["moved"]) == 4
    with pytest.raises(mover.MoveRefused, match="先撤销移动"):
        mover.assign_photo(bdir, 1, paths[0], take=True)           # group 2 has been moved
    mover.undo_group(bdir, 2)
    for p in paths[:3]:                                            # "撤销": back where they were
        mover.assign_photo(bdir, 1, p, take=True)
    assert _now(bdir) == {"1": ["A1.JPG", "A2.JPG", "X.JPG"], "2": ["B1.JPG"], "aside": []}
    d = read_decisions(bdir)
    assert not d["1"].get("gone") and not d["1"].get("exclude") and not d["2"].get("added")
    with pytest.raises(mover.MoveRefused):
        mover.assign_photo(bdir, 1, paths[0], take=True)           # it is there already


def test_group_merged_into_a_moved_one_is_moved_too(tmp_path):
    folder, bdir, paths = _two(tmp_path)
    _raw(folder, "A1.ORF")
    mover.apply_group(bdir, 2, FIGO, resolver=R)
    d = mover.assign_photo(bdir, 2, paths[0], take=True)
    assert len(d["moved"]) == 2 and len(d["raw"]) == 1 and not _exists(paths[0]) and _now(bdir)["1"] == ["A2.JPG", "X.JPG"]
    mover.undo_group(bdir, 2)
    assert _exists(paths[0]) and (folder / "A1.ORF").exists()


@pytest.mark.parametrize("typed, cn, sub_folder, label", [
    ("Ficus sp.", "榕属", "Ficus sp. 榕属", "Ficus sp."),
    ("Ficus", "榕属", "Ficus sp. 榕属", "Ficus sp."),
    ("Ficus sp. 1", "", "Ficus sp. 1", "Ficus sp. 1"),
    ("Ficus sp.", "", "Ficus sp", "Ficus sp."),                 # Windows drops a dot at the end of a folder name
])
def test_genus_only(tmp_path, typed, cn, sub_folder, label):
    folder, bdir, paths = _setup(tmp_path)
    d = mover.apply_group(bdir, 1, {"choice": "other", "sci": typed, "cn": cn}, resolver=R)
    assert os.listdir(folder) == [sub_folder] and d["sci"] == label
    assert read_decisions(bdir)["1"]["sci"] == label
    mover.undo_group(bdir, 1)
    assert all(_exists(p) for p in paths) and sorted(os.listdir(folder)) == ["IMG_1.jpg", "IMG_2.jpg"]


def test_genus_only_keeps_apart_from_species(tmp_path):
    folder, bdir, _paths = _setup(tmp_path)
    for name in ("Ficus 粗叶榕", "Ficus hirta 粗叶榕", "Ficus sp. 1 榕属"):       # "Ficus 粗叶榕": a species too
        (folder / name).mkdir()

    def goes_to():
        d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Ficus sp.", "cn": "榕属"}, resolver=R)
        mover.undo_group(bdir, 1)
        return Path(d["moved"][0][1]).parent.name
    assert goes_to() == "Ficus sp. 榕属"
    for name in ("Ficus 榕属", "Ficus", "Ficus sp"):                     # what is there already is used, "sp." first
        (folder / name).mkdir()
        assert goes_to() == name


def test_photo_folder_named_like_a_species_without_epithet(tmp_path):
    for name, stay in (("Ficus 粗叶榕", False), ("Ficus sp. 榕属", True)):
        folder, bdir, _paths = _setup(tmp_path / name, folder=tmp_path / name / name)
        d = mover.apply_group(bdir, 1, {"choice": "other", "sci": "Ficus sp.", "cn": "榕属"}, resolver=R)
        assert bool(d.get("in_place")) is stay


def test_photo_folder_not_connected(tmp_path):
    folder, bdir, _paths = _setup(tmp_path)
    os.rename(folder, tmp_path / "gone")
    with pytest.raises(mover.MoveRefused, match="照片文件夹现在打不开"):
        mover.apply_group(bdir, 1, {"choice": "cand:0", "sci": "Ficus hirta"}, resolver=R)
