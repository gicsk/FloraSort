"""legacy.import_legacy (SPEC 5.3, P1) on a synthetic plant-id data folder in tmp_path: runs ->
batches, Pl@ntNet / Bot.CLIP caches re-keyed by fingerprint, name caches, checklists, embeddings."""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pytest

from batch_helpers import make_ctx, photo_folder
from florasort import imaging
from florasort.app import shutdown
from florasort.cache import EmbedCache
from florasort.errors import BadInput
from florasort.fsutil import read_json, write_json
from florasort.legacy import import_legacy, load_embedding_npz
from florasort.sources.plantnet import cache_key


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


def _old_pn_name(paths, project="k-china", nb=3, lang="zh", rel="true") -> str:
    keys = sorted(_norm(p) for p in paths)
    src = json.dumps([keys, project, {"nb-results": nb, "lang": lang, "include-related-images": rel}],
                     ensure_ascii=False)
    return hashlib.sha1(src.encode("utf-8")).hexdigest()


@pytest.fixture
def legacy(tmp_path):
    """(plant-id dir, photo folder, photo paths): an old tool's data with one run of 2 groups,
    group 1 moved by the old mover."""
    folder = photo_folder(tmp_path / "photos", per_plant=2)
    photos = sorted(str(p) for p in folder.glob("*.jpg"))
    old = tmp_path / "plant-id"
    data = old / "data"
    run = data / "runs" / "yunkai_2021-08-30"
    (run / "thumbs").mkdir(parents=True)
    (run / "thumbs" / "81aeb63b5655b928.jpg").write_bytes(b"\xff\xd8thumb")
    (run / "thumbs" / "notathumb.txt").write_text("x")
    cand = {"sci": "Ficus hirta", "aliases": [], "cn": "粗叶榕", "family": "Moraceae", "family_cn": "桑科",
            "accepted": "", "share": 0.7, "evidence": {"Pl@ntNet": {"p": 0.62, "rank": 1}}, "gallery_ref": "",
            "gallery_sim": None, "related": [], "target": str(folder / "Ficus hirta 粗叶榕"), "target_exists": False,
            "archive_target": "", "target_note": ""}
    groups = [{"id": 1, "photos": [{"path": p, "thumb": "thumbs/81aeb63b5655b928.jpg", "time": "2021-08-30 10:00:00"}
                                   for p in photos[:2]],
               "confidence": "高", "candidates": [cand], "sources": {"Pl@ntNet": [[0, 0.62]]}, "plantnet_error": ""},
              {"id": 2, "photos": [{"path": p, "thumb": "", "time": "2021-08-30 10:05:00"} for p in photos[2:4]],
               "confidence": "低", "candidates": [], "sources": {}, "plantnet_error": "HTTPError 500"}]
    write_json(run / "results.json", {"folder": str(folder), "created": "20261028-2002", "updated": "20261028-2010",
                                      "project": "k-china", "checklist": str(old / "lists" / "罗坑.txt"),
                                      "sources": ["Pl@ntNet", "BioCLIP·名录内", "BioCLIP·全库"], "groups": groups})
    # the old mover moved group 1 into a species folder
    target = folder / "Ficus hirta 粗叶榕"
    target.mkdir()
    moved = []
    for p in photos[:2]:
        dst = str(target / os.path.basename(p))
        shutil.move(p, dst)
        moved.append([p, dst])
    write_json(run / "decisions.json", {"1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕",
                                              "applied": "2026-10-28 20:30:00", "moved": moved}})
    (run / "moves.csv").write_text("time,group,action,from,to\n", encoding="utf-8-sig")
    (data / "runs" / "broken").mkdir()
    (data / "runs" / "broken" / "results.json").write_text("{not json")

    # Pl@ntNet cache: group 2 (photos still in place) and one whose photos are gone
    pn = data / "plantnet_cache"
    pn.mkdir()
    write_json(pn / f"{_old_pn_name(photos[2:4])}.json",
               {"results": [{"score": 0.5, "species": {"scientificNameWithoutAuthor": "Cymbidium ensifolium"}}],
                "remainingIdentificationRequests": 400, "_paths": photos[2:4]})
    gone = [str(folder / "GONE.jpg")]
    write_json(pn / f"{_old_pn_name(gone)}.json", {"results": [], "status": 404, "_paths": gone})
    write_json(pn / "0000000000000000000000000000000000000000.json", {"results": [], "_paths": photos[4:5]})

    # Bot.CLIP cache keyed by "<name>|<size>" of a moved photo
    bc = data / "botclip_cache"
    bc.mkdir()
    size = os.path.getsize(moved[0][1])
    key = hashlib.sha1(f"{os.path.basename(photos[0])}|{size}".encode("utf-8")).hexdigest()
    write_json(bc / f"{key}.json", [{"species": "Ficus hirta", "zh_name": "粗叶榕", "confidence": 0.8}])

    # name caches
    write_json(data / "gbif_names.json", {"Ficus hirta": {"usageKey": 1, "status": "ACCEPTED"},
                                          "Bad name": {"error": "timeout"}})
    write_json(data / "zh_names.json", {"Ficus hirta": "粗叶榕"})
    write_json(data / "taxonclean.json", {"Ficus hirta": {"accepted_name": "Ficus hirta", "common_name": "粗叶榕"}})

    # embeddings (object array of paths, as the old tool saved them)
    emb = np.random.default_rng(0).standard_normal((3, 768)).astype(np.float32)
    np.savez(data / "archive_emb.npz", paths=np.array([photos[0], photos[2], str(folder / "GONE.jpg")], dtype=object),
             emb=emb)

    lists = old / "lists"
    lists.mkdir()
    (lists / "罗坑.txt").write_text("# 罗坑\nFicus hirta 粗叶榕\nCymbidium ensifolium 建兰\n", encoding="utf-8")
    (lists / "README.txt").write_text("not a checklist", encoding="utf-8")
    (old / "config.json").write_text('{"plantnet_api_key": "MUST-NOT-BE-READ"}', encoding="utf-8")
    return old, folder, photos, moved, emb


@pytest.fixture
def ctx(tmp_path):
    c = make_ctx(tmp_path / "home")
    yield c
    shutdown(c)


def _import(ctx, path) -> dict:
    job = ctx.jobs.submit("legacy_import", lambda j: import_legacy(str(path), ctx, j), lane="compute")
    assert job.wait(60)
    d = job.to_dict()
    assert d["state"] == "done", d
    return d["result"]


def test_import_legacy(ctx, legacy):
    old, folder, photos, moved, emb = legacy
    rep = _import(ctx, old)
    assert "MUST-NOT-BE-READ" not in json.dumps(rep, ensure_ascii=False)

    # runs -> batches
    assert [b["status"] for b in rep["batches"]] == ["imported"]
    bid = rep["batches"][0]["batch_id"]
    assert ctx.batches.find_by_folder(str(folder)) == bid
    res = ctx.batches.load_results(bid)
    assert res["schema"] == 2 and res["folder"] == str(folder) and res["created"] == "2026-10-28T20:02:00"
    assert res["sources"] == ["Pl@ntNet", "BioCLIP·名录内", "BioCLIP·全库"] and res["imported_from"] == "yunkai_2021-08-30"
    g1, g2 = res["groups"]
    assert g1["status"] == {"plantnet": "done", "bioclip": "done", "botclip": "off"}
    assert g2["status"]["plantnet"] == "error" and g2["errors"]["plantnet"] == "HTTPError 500"
    assert g1["photos"][0]["fp"] == imaging.fingerprint(moved[0][1])          # found where the old mover put it
    assert g1["candidates"][0]["cn_source"] == "" and g1["candidates"][0]["in_checklist"] is None
    assert res["settings"]["checklist_name"] == "罗坑" and res["settings"]["checklist_id"]
    bdir = ctx.batches.dir(bid)
    assert read_json(bdir / "decisions.json")["1"]["moved"] == moved
    assert (bdir / "moves.csv").is_file() and (bdir / "thumbs" / "81aeb63b5655b928.jpg").is_file()
    assert not (bdir / "thumbs" / "notathumb.txt").exists()
    assert ctx.batches.summary(bid)["moved"] == 1

    # checklists
    assert [c["status"] for c in rep["checklists"]] == ["imported"]
    assert res["settings"]["checklist_id"] == rep["checklists"][0]["id"]

    # names
    assert rep["names"] == {"gbif": 1, "inat_zh": 1, "taxonclean": 1}
    assert ctx.kv.get("inat_zh", "Ficus hirta") == "粗叶榕" and ctx.kv.get("gbif", "Bad name") is None

    # Pl@ntNet cache re-keyed by fingerprints
    fps = [imaging.fingerprint(p) for p in photos[2:4]]
    hit = ctx.kv.get("plantnet", cache_key(fps, "k-china", 3, "zh", True))
    assert hit["results"][0]["species"]["scientificNameWithoutAuthor"] == "Cymbidium ensifolium"
    assert hit["_fps"] == fps and "_paths" not in hit
    assert rep["plantnet"] == {"files": 3, "imported": 1, "already": 0, "photos_missing": 1, "unmatched": 1}

    # Bot.CLIP cache matched by name|size
    assert rep["botclip"]["imported"] == 1
    assert ctx.kv.get("botclip", imaging.fingerprint(moved[0][1]))[0]["species"] == "Ficus hirta"

    # embeddings -> emb_bioclip-2.sqlite (normalized), the missing photo skipped
    e = rep["embeddings"]
    assert e["imported"] == 2 and e["unavailable"] == 1
    cache = EmbedCache(ctx.paths.cache, "bioclip-2")
    try:
        vecs, found = cache.get_many([imaging.fingerprint(moved[0][1]), imaging.fingerprint(photos[2])])
    finally:
        cache.close()
    assert found.all()
    expect = emb[0] / np.linalg.norm(emb[0])
    assert float(vecs[0] @ expect) > 0.999

    # photos untouched by the import
    assert all(os.path.exists(dst) for _src, dst in moved) and all(os.path.exists(p) for p in photos[2:])


def test_import_legacy_twice_adds_nothing(ctx, legacy):
    old = legacy[0]
    _import(ctx, old)
    rep = _import(ctx, old / "data")                     # the data folder itself is accepted too
    assert [b["status"] for b in rep["batches"]] == ["exists"]
    assert [c["status"] for c in rep["checklists"]] == ["exists"]
    assert rep["names"] == {"gbif": 0, "inat_zh": 0, "taxonclean": 0}
    assert rep["plantnet"]["imported"] == 0 and rep["plantnet"]["already"] == 1
    assert rep["botclip"]["imported"] == 0 and rep["embeddings"]["imported"] == 0
    assert rep["embeddings"]["already"] == 2
    assert len(ctx.batches.list()) == 1


def test_not_a_legacy_folder(ctx, tmp_path):
    with pytest.raises(BadInput):
        import_legacy(str(tmp_path), ctx, None)


def test_npz_reader_refuses_other_pickles(tmp_path):
    import datetime
    import pickle
    p = tmp_path / "evil.npz"
    np.savez(p, paths=np.array([datetime.date(2020, 1, 1)], dtype=object), emb=np.zeros((1, 4), np.float32))
    with pytest.raises(pickle.UnpicklingError, match="不允许"):
        load_embedding_npz(p)
    ok = tmp_path / "ok.npz"
    np.savez(ok, paths=np.array(["a.jpg", "b.jpg"], dtype=object), emb=np.ones((2, 4), np.float32))
    paths, emb = load_embedding_npz(ok)
    assert paths == ["a.jpg", "b.jpg"] and emb.shape == (2, 4)
