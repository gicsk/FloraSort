"""fusion.py: gallery boost numerics, merging rules, confidence and the calibrated flag."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from florasort import fusion
from florasort.fusion import (BIOCLIP_LISTS, DEFAULT_WEIGHTS, SOURCE_LABELS, GalleryParams, boosted_softmax,
                                 confidence, fuse, group_calibrated, open_with_gallery, top_k)


def ident(name: str) -> str:
    return "n:" + name


SYN = {"Schefflera heptaphylla": "w:1", "Heptapleurum heptaphyllum": "w:1"}


def syn_key(name: str) -> str:
    return SYN.get(name, "n:" + name)


# -- constants ----------------------------------------------------------------------------------
def test_source_keys_and_labels():
    assert set(SOURCE_LABELS) == {"plantnet", "checklist", "bioclip", "learned", "baidu", "botclip"}
    assert SOURCE_LABELS["botclip"] == "Bot.CLIP" and SOURCE_LABELS["baidu"] == "百度"
    assert BIOCLIP_LISTS == ("checklist", "bioclip", "learned")
    assert DEFAULT_WEIGHTS == {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0, "learned": 3.0, "baidu": 1.0, "botclip": 1.0}


def test_gallery_params_from_dict():
    gp = GalleryParams.from_dict({"open_s0": 0.9, "open_w": "20", "calibrated": False, "other": 1})
    assert (gp.open_s0, gp.open_w, gp.checklist_s0, gp.checklist_w, gp.calibrated) == (0.9, 20.0, 0.8, 5.0, False)
    assert GalleryParams.from_dict(None) == GalleryParams()
    assert GalleryParams().to_dict()["calibrated"] is True


def test_per_model_calibration_fields():
    # every default is BioCLIP 2's calibration, so old model.json blocks behave as before
    gp = GalleryParams()
    assert (gp.checklist_temperature, gp.weight_checklist, gp.weight_bioclip) == (1.0, None, None)
    assert (gp.conf_checklist_high, gp.conf_checklist_mid, gp.conf_bioclip_mid, gp.conf_plantnet_mid) == (0.9, 0.5, 0.5, 0.5)
    assert gp.weights(DEFAULT_WEIGHTS) == DEFAULT_WEIGHTS
    gp = GalleryParams.from_dict({"checklist_temperature": 1.6, "weight_checklist": 1.0, "weight_bioclip": None,
                                  "conf_checklist_high": 0.99})
    assert gp.checklist_temperature == 1.6 and gp.conf_checklist_high == 0.99
    w = gp.weights(dict(DEFAULT_WEIGHTS, learned=2.0))
    assert w["checklist"] == 1.0 and w["bioclip"] == 1.0 and w["learned"] == 2.0 and w["plantnet"] == 1.0
    assert GalleryParams.from_dict({"checklist_temperature": 0}).checklist_temperature == 1.0   # ignored


def test_boosted_softmax_temperature_flattens():
    logits = np.array([20.0, 18.0, 15.0])
    p1 = boosted_softmax(logits, [-1.0] * 3, 0.8, 5.0)
    p2 = boosted_softmax(logits, [-1.0] * 3, 0.8, 5.0, temperature=2.0)
    e = np.exp(logits / 2.0 - (logits / 2.0).max())
    np.testing.assert_allclose(p2, e / e.sum())
    assert p2.argmax() == p1.argmax() and p2.max() < p1.max()
    # the gallery boost is added after scaling
    p3 = boosted_softmax(np.array([10.0, 10.0]), [0.9, -1.0], 0.8, 5.0, temperature=4.0)
    np.testing.assert_allclose(p3[0] / p3[1], math.exp(0.5))


def test_confidence_thresholds_follow_the_model():
    best = {"probs": {"checklist": 0.95}, "ranks": {"checklist": 1}}
    assert confidence(best) == ("高", True)
    strict = GalleryParams(conf_checklist_high=0.99, conf_checklist_mid=0.97)
    assert confidence(best, params=strict) == ("低", True)
    assert confidence(best, params=GalleryParams(conf_checklist_high=0.99)) == ("中", True)
    pn = {"probs": {"plantnet": 0.55}, "ranks": {"plantnet": 1}}
    assert confidence(pn, params=strict) == ("中", True)
    assert confidence(pn, params=GalleryParams(conf_plantnet_mid=0.6)) == ("低", True)


# -- boosted_softmax ---------------------------------------------------------------------------------
def test_boosted_softmax_without_gallery_is_softmax():
    logits = np.array([20.0, 18.0, 15.0])
    p = boosted_softmax(logits, [-1.0, -1.0, -1.0], 0.8, 5.0)
    e = np.exp(logits - logits.max())
    np.testing.assert_allclose(p, e / e.sum())
    assert math.isclose(p.sum(), 1.0)


def test_boosted_softmax_boost_only_above_threshold():
    logits = np.array([10.0, 10.0, 10.0])
    p = boosted_softmax(logits, [0.9, 0.8, 0.5], 0.8, 5.0)
    # +5 * (0.9 - 0.8) = +0.5 on the first; 0.8 and 0.5 get nothing
    expected = np.exp(np.array([0.5, 0.0, 0.0]))
    np.testing.assert_allclose(p, expected / expected.sum())
    assert p[1] == p[2]


def test_boosted_softmax_float32_input():
    # 29.5 + 5 * (0.95 - 0.8) = 30.25 > 30
    p = boosted_softmax(np.array([30.0, 29.5], dtype=np.float32), np.array([-1.0, 0.95], dtype=np.float32), 0.8, 5.0)
    assert p.argmax() == 1 and math.isclose(float(p.sum()), 1.0, rel_tol=1e-6)


# -- open_with_gallery --------------------------------------------------------------------------------
def test_open_with_gallery_lifts_lookalike_archive_species():
    open_top = [("Ficus hirta", 0.5), ("Ficus pumila", 0.2), ("Ficus variegata", 0.1)]
    species = ["Ficus hirta", "Ficus esquiroliana", "Rhodomyrtus tomentosa"]
    log_p = np.log(np.array([0.5, 0.05, 1e-6]))
    sims = np.array([0.80, 0.95, 0.99])
    out = open_with_gallery(open_top, log_p, species, sims, 0.85, 40.0, k=3)
    names = [n for n, _ in out]
    # Ficus esquiroliana: log 0.05 + 40 * 0.10 = +1.0 -> capped at 1.0, first
    assert names[0] == "Ficus esquiroliana" and out[0][1] == 1.0
    # Rhodomyrtus: log 1e-6 + 40 * 0.14 = -8.2 -> exp ~ 2.7e-4, not in the top 3
    assert "Rhodomyrtus tomentosa" not in names
    assert names[1:] == ["Ficus hirta", "Ficus pumila"]
    assert out[1][1] == pytest.approx(0.5)


def test_open_with_gallery_keeps_the_larger_score_and_k():
    open_top = [("A a", 0.6), ("B b", 0.3)]
    out = open_with_gallery(open_top, np.log(np.array([0.6, 0.01])), ["A a", "C c"], np.array([-1.0, -1.0]),
                            0.85, 40.0, k=2)
    assert out == [("A a", pytest.approx(0.6)), ("B b", pytest.approx(0.3))]
    out1 = open_with_gallery(open_top, np.log(np.array([0.6, 0.01])), ["A a", "C c"], np.array([-1.0, -1.0]),
                             0.85, 40.0, k=1)
    assert len(out1) == 1


def test_open_with_gallery_zero_probability_and_empty_archive():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = open_with_gallery([("A a", 0.0), ("B b", 0.4)], np.zeros(0), [], np.zeros(0), 0.85, 40.0, k=3)
    assert [n for n, _ in out] == ["B b", "A a"]
    assert out[1][1] == 0.0


def test_top_k():
    assert top_k(["a", "b", "c"], np.array([0.2, 0.5, 0.3]), 2) == [("b", 0.5), ("c", 0.3)]


# -- fuse ---------------------------------------------------------------------------------------------
def test_fuse_bioclip_lists_count_once_others_add():
    sources = {"bioclip": [("X x", 0.8)], "checklist": [("X x", 0.6)], "plantnet": [("X x", 0.3)]}
    [c] = fuse(sources, ident)
    # max(1.0 * 0.8, 1.5 * 0.6) + 1.0 * 0.3
    assert c["score"] == pytest.approx(0.9 + 0.3)
    assert c["probs"] == {"bioclip": 0.8, "checklist": 0.6, "plantnet": 0.3}
    assert c["ranks"] == {"bioclip": 1, "checklist": 1, "plantnet": 1}


def test_fuse_botclip_is_additive_with_weight_one():
    sources = {"bioclip": [("X x", 0.5), ("Y y", 0.4)], "botclip": [("Y y", 0.5), ("X x", 0.1)]}
    ranked = fuse(sources, ident)
    assert [c["names"][0] for c in ranked] == ["Y y", "X x"]
    assert ranked[0]["score"] == pytest.approx(0.4 + 0.5)
    assert ranked[1]["score"] == pytest.approx(0.5 + 0.1)
    assert "botclip" not in BIOCLIP_LISTS


def test_fuse_learned_is_a_bioclip_list_with_weight_three():
    sources = {"bioclip": [("X x", 0.9)], "learned": [("X x", 0.99)], "plantnet": [("Y y", 1.0)]}
    ranked = fuse(sources, ident)
    assert ranked[0]["names"] == ["X x"] and ranked[0]["score"] == pytest.approx(3 * 0.99)
    ranked = fuse(sources, ident, {**DEFAULT_WEIGHTS, "learned": 0.5})
    assert ranked[0]["names"] == ["Y y"]
    assert ranked[1]["score"] == pytest.approx(0.9)


def test_fuse_merges_synonyms_and_keeps_best_rank_per_source():
    sources = {"plantnet": [("Schefflera heptaphylla", 0.4), ("Heptapleurum heptaphyllum", 0.5)],
               "bioclip": [("Heptapleurum heptaphyllum", 0.2)]}
    [c] = fuse(sources, syn_key)
    assert c["names"] == ["Schefflera heptaphylla", "Heptapleurum heptaphyllum"]
    assert c["probs"]["plantnet"] == 0.5 and c["ranks"]["plantnet"] == 2
    assert c["score"] == pytest.approx(0.2 + 0.5)


def test_fuse_key_fn_called_once_per_name_and_top_n():
    calls = []

    def key(n):
        calls.append(n)
        return ident(n)

    sources = {"plantnet": [("A a", 0.5), ("B b", 0.3), ("C c", 0.1)], "bioclip": [("B b", 0.6), ("A a", 0.1)]}
    ranked = fuse(sources, key, top_n=2)
    assert sorted(calls) == ["A a", "B b", "C c"]
    assert [c["names"][0] for c in ranked] == ["B b", "A a"]
    assert fuse({}, key) == []
    assert fuse({"plantnet": []}, key) == []


def test_fuse_unknown_source_has_no_weight():
    ranked = fuse({"plantnet": [("A a", 0.2)], "mystery": [("B b", 0.9)]}, ident)
    assert ranked[0]["names"] == ["A a"]
    assert ranked[1]["score"] == 0.0


# -- confidence ---------------------------------------------------------------------------------------
def cand(**probs_ranks):
    probs = {k: v[0] for k, v in probs_ranks.items()}
    ranks = {k: v[1] for k, v in probs_ranks.items()}
    return {"names": ["X x"], "probs": probs, "ranks": ranks, "score": 1.0}


@pytest.mark.parametrize("best, expected", [
    (None, ("低", True)),
    (cand(plantnet=(0.2, 1), checklist=(0.3, 1)), ("高", True)),             # rule 1
    (cand(plantnet=(0.2, 1), bioclip=(0.1, 1)), ("高", True)),               # rule 1
    (cand(checklist=(0.9, 1)), ("高", True)),                                # rule 2
    (cand(plantnet=(0.3, 1), botclip=(0.2, 1)), ("中", False)),              # rule 5: right 73 % only
    (cand(checklist=(0.3, 1), botclip=(0.2, 1)), ("低", True)),              # Pl@ntNet answered otherwise
    (cand(plantnet=(0.5, 1), botclip=(0.2, 2)), ("中", True)),               # rule 4
    (cand(checklist=(0.89, 1)), ("中", True)),                               # rule 4
    (cand(bioclip=(0.5, 1), plantnet=(0.9, 2)), ("中", True)),               # rule 4
    (cand(botclip=(0.5, 1), plantnet=(0.4, 2)), ("中", False)),              # rule 5
    (cand(botclip=(0.49, 1)), ("低", True)),                                 # rule 6
    (cand(plantnet=(0.49, 1)), ("低", True)),
    (cand(learned=(0.99, 1)), ("中", False)),                               # rule 5b: the LLM must not replace it
    (cand(learned=(0.99, 1), checklist=(0.95, 1)), ("高", True)),
    (cand(learned=(0.99, 2), bioclip=(0.2, 1)), ("低", True)),
    (cand(plantnet=(0.9, 2), checklist=(0.95, 2)), ("低", True)),
])
def test_confidence_rules(best, expected):
    assert confidence(best, ["plantnet", "checklist", "bioclip", "botclip"]) == expected


@pytest.mark.parametrize("best, expected", [
    (cand(checklist=(0.3, 1), botclip=(0.2, 1)), ("高", False)),
    (cand(checklist=(0.3, 2), bioclip=(0.1, 1), botclip=(0.2, 1)), ("高", False)),
    (cand(checklist=(0.95, 1), botclip=(0.2, 1)), ("高", True)),             # BioCLIP alone is enough
    (cand(checklist=(0.3, 2), botclip=(0.2, 1)), ("低", True)),
    (cand(botclip=(0.6, 1)), ("中", False)),
])
def test_botclip_stands_in_for_plantnet(best, expected):
    """Without a Pl@ntNet answer, Bot.CLIP agreeing with BioCLIP counts as Pl@ntNet would."""
    assert confidence(best, ["checklist", "bioclip", "botclip"]) == expected


def test_confidence_rule_order_plantnet_and_checklist_before_botclip():
    assert confidence(cand(plantnet=(0.1, 1), checklist=(0.1, 1), botclip=(0.9, 1))) == ("高", True)


# -- calibrated flag ----------------------------------------------------------------------------------
def test_group_calibrated():
    assert group_calibrated(True, True, ["plantnet", "checklist", "bioclip"]) is True
    assert group_calibrated(False, True, ["plantnet"]) is False                 # Bot.CLIP rule
    assert group_calibrated(True, False, ["bioclip"]) is False                  # model not bioclip-2
    assert group_calibrated(True, True, ["plantnet", "botclip"]) is False       # Bot.CLIP contributed
    assert group_calibrated(True, True, ["bioclip", "learned"]) is False        # learning layer contributed
    assert group_calibrated(True, True, []) is True


def test_end_to_end_group_like_identifier():
    """sources -> fuse -> confidence -> calibrated, as Identifier.identify does it."""
    sources = {"bioclip": [("Ficus hirta", 0.7)], "checklist": [("Ficus hirta", 0.95)],
               "plantnet": [("Ficus hirta", 0.6), ("Ficus pumila", 0.1)], "botclip": [("Ficus hirta", 0.4)]}
    ranked = fuse(sources, ident)
    active = list(sources)
    level, rule_ok = confidence(ranked[0], active)
    assert (level, rule_ok) == ("高", True)
    assert group_calibrated(rule_ok, True, active) is False
    no_bot = {k: v for k, v in sources.items() if k != "botclip"}
    level, rule_ok = confidence(fuse(no_bot, ident)[0], list(no_bot))
    assert group_calibrated(rule_ok, True, list(no_bot)) is True


def test_module_has_no_network_or_torch_imports():
    src = open(fusion.__file__, encoding="utf-8").read()
    for banned in ("import requests", "import torch", "import pandas", "open_clip"):
        assert banned not in src
