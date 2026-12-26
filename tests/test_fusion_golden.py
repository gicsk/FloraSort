"""New fusion vs. the legacy plant-id code, record by record (SPEC 12, fixture from
tools/make_fusion_golden.py run on data/eval/{dapeng,archive}/records.json, top 3 per source)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from florasort import fusion

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "fusion_golden.json"


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tune():
    spec = importlib.util.spec_from_file_location("tune_weights", ROOT / "tools" / "tune_weights.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cases(golden):
    for rec in golden["records"]:
        for name, case in rec["cases"].items():
            yield rec, name, case


def test_fixture_shape(golden):
    assert golden["schema"] == 1
    assert golden["per_source"] == 3
    assert {r["set"] for r in golden["records"]} == {"dapeng", "archive"}
    assert len(golden["records"]) == 88 + 120
    assert sum(1 for _ in _cases(golden)) > 600
    assert any("full+botclip" in r["cases"] for r in golden["records"])
    for rec in golden["records"]:            # photo paths are not part of the fixture
        assert "photos" not in rec
        assert all(len(v) <= 3 for v in rec["sources"].values())


def test_default_weights_match_legacy(golden):
    legacy = golden["legacy"]["weights"]
    for k, v in legacy.items():
        assert fusion.DEFAULT_WEIGHTS[k] == v
    assert fusion.DEFAULT_WEIGHTS["botclip"] == 1.0
    assert fusion.BIOCLIP_LISTS == ("checklist", "bioclip", "learned")


def test_fuse_and_confidence_match_legacy_exactly(golden):
    key_map = golden["key_map"]
    checked = 0
    for rec, name, case in _cases(golden):
        sources = {s: [tuple(x) for x in rec["sources"][s]] for s in case["sources"]}
        if case["weights"] is not None:
            assert case["weights"] == {k: fusion.DEFAULT_WEIGHTS[k] for k in case["weights"]}
        ranked = fusion.fuse(sources, key_map.__getitem__, fusion.DEFAULT_WEIGHTS)
        where = f"{rec['set']}#{rec['i']} {name}"
        assert len(ranked) == case["n"], where
        got = [[c["names"], c["score"]] for c in ranked[:len(case["top"])]]
        assert got == case["top"], where                     # names, order and scores bit for bit
        best = ranked[0] if ranked else None
        if case["best"] is None:
            assert best is None
        else:
            assert best["probs"] == case["best"]["probs"], where
            assert best["ranks"] == case["best"]["ranks"], where
        level, rule_ok = fusion.confidence(best, case["sources"])
        if "botclip" in case["sources"]:
            # the legacy rules ignore Bot.CLIP; the new Bot.CLIP rules (3 and 5) are the
            # uncalibrated ones, every other rule must give the legacy answer
            if rule_ok:
                assert level == case["confidence"], where
        else:
            assert (level, rule_ok) == (case["confidence"], True), where
        checked += 1
    assert checked > 600


def test_top_n_cut(golden):
    rec = golden["records"][0]
    case = rec["cases"]["full"]
    sources = {s: rec["sources"][s] for s in case["sources"]}
    ranked = fusion.fuse(sources, golden["key_map"].__getitem__, top_n=2)
    assert [[c["names"], c["score"]] for c in ranked] == case["top"][:2]


def test_boosted_softmax_matches_legacy(golden):
    for case in golden["numeric"]["boosted_softmax"]:
        p = fusion.boosted_softmax(np.array(case["logits"]), case["sims"], case["s0"], case["w"])
        assert p.tolist() == case["p"]


def test_open_with_gallery_matches_legacy(golden):
    for case in golden["numeric"]["open_with_gallery"]:
        out = fusion.open_with_gallery([tuple(x) for x in case["open_top"]], np.array(case["archive_log_p"]),
                                       case["species"], np.array(case["sims"]), case["s0"], case["w"], k=case["k"])
        assert [[n, p] for n, p in out] == case["out"]


def test_gallery_params_defaults_are_the_legacy_constants(golden):
    gp = fusion.GalleryParams()
    bs = golden["numeric"]["boosted_softmax"][0]
    og = golden["numeric"]["open_with_gallery"][0]
    assert (gp.checklist_s0, gp.checklist_w) == (bs["s0"], bs["w"])
    assert (gp.open_s0, gp.open_w) == (og["s0"], og["w"])
    assert gp.calibrated is True


def test_tune_weights_accuracy_matches_legacy(golden, tune):
    keys = tune.GoldenKeys(golden)
    sets = tune.golden_sets(golden)
    for item in golden["accuracy"]:
        got = {n: tune.accuracy(recs, item["weights"], keys) for n, recs in sets.items()}
        assert got == item["acc"], item["weights"]
    # per-record top-1 hits of the default fusion
    by_set = {(r["set"], r["i"]): r for r in golden["records"]}
    for (set_name, i), r in by_set.items():
        srcs = {k: v for k, v in r["sources"].items() if k in ("plantnet", "checklist", "bioclip")}
        preds = [c["names"][0] for c in fusion.fuse(srcs, keys.canonical_key)]
        assert tune.hits(preds, r["species"], keys)[0] == r["top1_ok"], (set_name, i)


def test_tune_weights_grid_matches_legacy(golden, tune):
    keys = tune.GoldenKeys(golden)
    sets = tune.golden_sets(golden)
    grid = golden["grid"]["grid"]
    assert grid == tune.GRID
    results = tune.grid_search(sets, grid, keys)
    w, acc = tune.best(results)
    assert w == golden["grid"]["best"]["weights"]
    assert acc == golden["grid"]["best"]["acc"]
    lines = tune.report(results, list(sets))
    assert lines[0].startswith("best average:")
    assert any(line.startswith("tuned without dapeng") for line in lines)
