"""BatchStore, batch ids, summaries and remap_decisions (SPEC 4.12 / 5.3)."""
from __future__ import annotations

import os
import re

import pytest

from batch_helpers import FakeResolver
from florasort.batches import (BATCH_ID_RE, BatchStore, batch_id, decision_state, moved_group_ids,
                                  pending_lists, read_decisions, remap_decisions, write_decisions)
from florasort.errors import NotFound
from florasort.fsutil import read_json, write_json


def _results(folder: str, groups=None, **kw) -> dict:
    return {"schema": 2, "folder": folder, "created": "2026-11-18T10:00:00", "updated": "2026-11-18T10:00:00",
            "incomplete": False, "settings": {"project": "k-china"}, "groups": groups or [], **kw}


def _group(gid: int, conf="高", status=None, cands=("Ficus hirta",)) -> dict:
    return {"id": gid, "photos": [{"path": f"D:\\x\\{gid}.jpg", "fp": f"{gid:020d}", "thumb": "", "time": ""}],
            "confidence": conf, "status": status or {"plantnet": "done", "bioclip": "done", "botclip": "off"},
            "candidates": [{"sci": s, "target": f"D:\\x\\{s}"} for s in cands]}


@pytest.fixture
def store(tmp_path) -> BatchStore:
    return BatchStore(tmp_path / "batches")


# -- ids ------------------------------------------------------------------------------------------
def test_batch_id_format_and_regex():
    bid = batch_id(r"D:\照片\图片资料\2021.8.26-31 云开山（张三）\2021-8-30")
    assert re.fullmatch(r"2021-8-30-[0-9a-f]{6}", bid)
    assert re.match(BATCH_ID_RE, bid)
    odd = batch_id(r"D:\照片\2021.8.26-31 云开山（张三）")
    assert re.match(BATCH_ID_RE, odd) and odd.startswith("2021.8.26-31_云开山_张三_")
    long = batch_id("D:\\" + "很长的文件夹名" * 20)
    assert re.match(BATCH_ID_RE, long) and len(long) <= 47
    assert not batch_id(r"D:\.hidden").startswith(".")


def test_batch_id_ignores_case_and_separators():
    assert batch_id(r"D:\Photos\2021-8-30") == batch_id("d:/photos/2021-8-30/") == batch_id(r"D:\Photos\.\2021-8-30")
    assert batch_id(r"D:\Photos\2021-8-30") != batch_id(r"E:\Photos\2021-8-30")


@pytest.mark.parametrize("bad", ["..", ".", "a/b", "a\\b", "x" * 61, "", "a:b", "a\x00", "../batches"])
def test_dir_rejects_bad_ids(store, bad):
    with pytest.raises(NotFound):
        store.dir(bad)


def test_dir_stays_inside_root(store):
    d = store.dir("2021-8-30-abc123")
    assert d.parent == store.root.resolve()


# -- save / load / list ---------------------------------------------------------------------------
def test_save_results_writes_summary_and_pending(store, tmp_path):
    folder = str(tmp_path / "2021-8-30")
    bid = store.new_id(folder)
    groups = [_group(1), _group(2, "中", {"plantnet": "pending", "bioclip": "done", "botclip": "off"}),
              _group(3, "低", {"plantnet": "done", "bioclip": "done", "botclip": "pending"})]
    store.save_results(bid, _results(folder, groups))
    res = store.load_results(bid)
    assert res["schema"] == 2 and res["batch_id"] == bid
    assert res["pending"] == {"plantnet": [2], "baidu": [], "botclip": [3], "llm": []}
    info = read_json(store.dir(bid) / "batch.json")
    assert info["batch_id"] == bid and info["name"] == "2021-8-30" and info["folder"] == folder
    assert info["groups"] == 3 and info["conf"] == {"高": 1, "中": 1, "低": 1}
    assert info["pending"] == {"plantnet": 1, "baidu": 0, "botclip": 1, "llm": 0}
    assert info["moved"] == 0 and info["incomplete"] is False
    assert info["settings"] == {"project": "k-china"}
    assert store.summary(bid)["groups"] == 3


def test_find_by_folder_and_new_id(store, tmp_path):
    folder = tmp_path / "Photos" / "2021-8-30"
    assert store.find_by_folder(folder) is None
    bid = store.new_id(folder)
    store.save_results(bid, _results(str(folder)))
    assert store.find_by_folder(str(folder).upper()) == bid
    assert store.find_by_folder(str(folder) + os.sep) == bid
    assert store.new_id(folder) == bid                       # same folder -> same batch
    other = tmp_path / "Other" / "2021-8-30"
    assert store.find_by_folder(other) is None
    assert store.new_id(other) != bid


def test_new_id_suffix_on_collision(store, tmp_path):
    folder_a, folder_b = tmp_path / "a" / "x", tmp_path / "b" / "x"
    taken = batch_id(folder_b)
    store.save_results(taken, _results(str(folder_a)))     # simulate a hash collision
    assert store.new_id(folder_b) == f"{taken}-2"
    store.save_results(f"{taken}-2", _results(str(folder_b)))
    assert store.find_by_folder(folder_b) == f"{taken}-2"
    assert store.find_by_folder(folder_a) == taken


def test_list_newest_first_and_summary_tracks_moves(store, tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    store.save_results("a-000001", _results(a, [_group(1)], updated="2026-11-18T10:00:00"))
    store.save_results("b-000002", _results(b, [_group(1), _group(2)], updated="2026-11-18T11:00:00"))
    (store.root / "junk").mkdir()                            # ignored: no batch.json / results.json
    assert [s["batch_id"] for s in store.list()] == ["b-000002", "a-000001"]
    write_decisions(store.dir("a-000001"), {"1": {"choice": "cand:0", "sci": "Ficus hirta", "applied": "x",
                                                  "moved": [["p", "q"]]}})
    s = store.summary("a-000001")
    assert s["moved"] == 1 and s["decided"] == 1
    assert store.load_decisions("a-000001")["1"]["applied"] == "x"


def test_summary_rebuilt_without_batch_json(store, tmp_path):
    store.save_results("a-000001", _results(str(tmp_path / "a"), [_group(1)]))
    (store.dir("a-000001") / "batch.json").unlink()
    assert store.summary("a-000001")["groups"] == 1


def test_unknown_batch_is_not_found(store):
    with pytest.raises(NotFound):
        store.load_results("nope-123456")
    with pytest.raises(NotFound):
        store.summary("nope-123456")
    with pytest.raises(NotFound):
        store.delete("nope-123456")


def test_delete_removes_record_only(store, tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "IMG_1.jpg").write_bytes(b"jpeg")
    bid = store.new_id(photos)
    store.save_results(bid, _results(str(photos), [_group(1)]))
    (store.dir(bid) / "thumbs").mkdir()
    (store.dir(bid) / "thumbs" / "0123456789abcdef.jpg").write_bytes(b"t")
    store.delete(bid)
    assert not store.dir(bid).exists()
    assert (photos / "IMG_1.jpg").read_bytes() == b"jpeg"
    assert store.list() == []


# -- decisions ------------------------------------------------------------------------------------
def test_decision_state():
    assert decision_state(None) == "none"
    assert decision_state({"choice": "skip"}) == "skip"
    assert decision_state({"choice": "cand:1", "sci": "Ficus hirta"}) == "selected"
    assert decision_state({"choice": "other", "sci": "Ficus hirta"}) == "selected"
    assert decision_state({"choice": "other", "sci": ""}) == "none"
    assert decision_state({"choice": "cand:0", "applied": "2026-11-18 10:00:00"}) == "moved"


def test_moved_group_ids(tmp_path):
    write_decisions(tmp_path, {"1": {"choice": "cand:0", "applied": "t"}, "2": {"choice": "cand:0"}, "3": "junk"})
    assert moved_group_ids(tmp_path) == {"1"}
    assert moved_group_ids(tmp_path / "missing") == set()
    write_decisions(tmp_path, {"1": {"deleted": ["a"], "gone": True}, "2": {"deleted": ["b"]}})
    assert moved_group_ids(tmp_path) == {"1"}                     # nothing left of it: finished too


def test_deleted_photos_are_not_counted(tmp_path):
    store = BatchStore(tmp_path / "batches")
    photos = lambda *names: [{"path": f"D:\\x\\{n}.jpg"} for n in names]
    groups = [{**_group(1, status={"plantnet": "pending"}), "photos": photos("a", "b")},
              {**_group(2, status={"plantnet": "pending"}), "photos": photos("c")},
              {**_group(3), "photos": photos("d")}]
    bid = batch_id("D:\\x")
    store.save_results(bid, {"folder": "D:\\x", "groups": groups})
    assert (store.summary(bid)["groups"], store.summary(bid)["photos"], store.summary(bid)["pending"]["plantnet"]) == (3, 4, 2)
    write_decisions(store.dir(bid), {"1": {"choice": "cand:0", "sci": "A b", "deleted": ["D:\\x\\a.jpg"]},
                                     "2": {"choice": "cand:0", "sci": "A b", "deleted": ["D:\\x\\c.jpg"], "gone": True}})
    store.refresh_summary(bid)
    s = store.summary(bid)
    assert (s["groups"], s["photos"], s["pending"]["plantnet"], s["decided"], s["draft"]) == (2, 2, 1, 1, False)
    assert sum(s["conf"].values()) == 2


def test_pending_lists():
    groups = [_group(1, status={"plantnet": "pending", "botclip": "pending"}), _group(2), {"id": 3}]
    assert pending_lists(groups) == {"plantnet": [1], "baidu": [], "botclip": [1], "llm": []}


def test_remap_decisions_follows_species(tmp_path):
    resolver = FakeResolver()
    write_decisions(tmp_path, {
        "1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕", "target": "old"},
        "2": {"choice": "cand:1", "sci": "Schefflera heptaphylla", "target": "old"},   # synonym in new list
        "3": {"choice": "cand:0", "sci": "Lantana camara", "target": "old"},           # gone -> other
        "4": {"choice": "cand:0", "sci": "Ficus hirta", "applied": "t", "target": "old"},  # moved: untouched
        "5": {"choice": "skip"},
        "9": {"choice": "cand:0", "sci": "Ficus hirta", "target": "old"},              # group not recomputed
    })
    groups = [_group(1, cands=("Ficus pumila", "Ficus hirta")),
              _group(2, cands=("Heptapleurum heptaphyllum",)),
              _group(3, cands=("Bidens pilosa",)),
              _group(4, cands=("Bidens pilosa",)),
              _group(5, cands=("Bidens pilosa",))]
    remap_decisions(tmp_path, groups, resolver)
    d = read_decisions(tmp_path)
    assert d["1"]["choice"] == "cand:1" and d["1"]["target"] == "D:\\x\\Ficus hirta"
    assert d["2"]["choice"] == "cand:0" and d["2"]["target"] == "D:\\x\\Heptapleurum heptaphyllum"
    assert d["3"]["choice"] == "other" and d["3"]["sci"] == "Lantana camara"
    assert d["4"] == {"choice": "cand:0", "sci": "Ficus hirta", "applied": "t", "target": "old"}
    assert d["5"] == {"choice": "skip"}
    assert d["9"]["choice"] == "cand:0" and d["9"]["target"] == "old"


def test_remap_without_decisions_file_is_noop(tmp_path):
    remap_decisions(tmp_path, [_group(1)], FakeResolver())
    assert not (tmp_path / "decisions.json").exists()


def test_write_decisions_is_plain_json(tmp_path):
    write_decisions(tmp_path, {"1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}})
    text = (tmp_path / "decisions.json").read_text(encoding="utf-8")
    assert "粗叶榕" in text                                  # ensure_ascii=False, like the old mover
    write_json(tmp_path / "decisions.json", {"x": 1})
    assert read_decisions(tmp_path) == {"x": 1}
