"""Combine the candidate lists of the identification sources (port of plant-id fusion.py).

Sources (internal keys, SPEC 3.5):
  plantnet   Pl@ntNet, top 3
  checklist  BioCLIP restricted to the checklist (名录内), top 3, boosted by look-alike gallery photos
  bioclip    BioCLIP over all ~350k plant species (全库), top 3, same boost
  learned    a learning layer: one archive species, only when it is very sure (图库学习)
  baidu      百度植物识别, top 3, scores averaged over the photos sent
  botclip    Bot.CLIP-100K, confidences averaged over the photos sent (uncalibrated)
The BioCLIP lists come from the same image embedding, so they count as one tool: a species gets
the strongest of its weighted BioCLIP scores, plus the weighted scores of the other tools. A tool
that does not list a candidate contributes nothing, so a species outside one tool's coverage is
not penalized. Pure numpy; names are merged with an injected key function (one key per species).

Blind tests with BioCLIP 2 (plant-id README), top-1: Dapeng (88 observations, iNat checklist 62%
complete) 65.9%, archive hold-out (120 observations, complete checklist) 65.0%. Weight grids,
power transforms, rule-based variants and adding the BioCLIP scores instead of taking the larger
all landed within 64-67%.

Baidu with BioCLIP 2.5 (December 2026, 87 Dapeng / 368 archive groups / archive with 65 % of the checklist;
2 photos per group, weight 1.0 fixed beforehand), top-1:
  Pl@ntNet + BioCLIP 73.6 / 73.4 / 64.9, with Baidu too 73.6 / 77.2 / 70.4, Baidu + BioCLIP 72.4 / 77.2 / 69.3
  without BioCLIP: Pl@ntNet 49.4 / 43.8, with Baidu 58.6 / 63.0 (all photos instead of 2: 62.1 / 64.4)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Callable, Iterable

import numpy as np

SOURCE_LABELS = {"plantnet": "Pl@ntNet", "checklist": "BioCLIP·名录内", "bioclip": "BioCLIP·全库",
                 "learned": "图库学习", "baidu": "百度", "botclip": "Bot.CLIP"}
BIOCLIP_LISTS = ("checklist", "bioclip", "learned")
DEFAULT_WEIGHTS = {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0, "learned": 3.0, "baidu": 1.0, "botclip": 1.0}

# Learning layer defaults (old identify_folder --learn / eval_adapt): each archive species' text
# embedding is pulled toward the mean of your photos of it, normalize(text + ALPHA * photo mean);
# the answer is used only when its probability >= THRESHOLD. Archive hold-out without checklist:
# species photographed before 45 -> 71% top-1, species new to you 44 -> 40% (BioCLIP 2).
# The probability only compares the species of the layer: of a species that is not among them it is as sure
# as of the others. BioCLIP 2.5 is sharper and answered 2.5 times as many groups, most of them wrong, so for it
# the group also has to look like the species or one of its photos (GalleryParams.learned_min_sim, open_s0;
# pipeline.Identifier._learned). December 2026, all sources,
# 368 archive groups (96 of species photographed before) with the full checklist / 65 % of it / none, top-1:
#   no layer 76.4 / 69.6 / 65.2;  weight 3 without the limit 69.8 / 65.2 / 59.8, with it 74.7 / 69.6 / 64.4;
#   weight 1.5 with the limit 76.4 / 70.1 / 65.2: photographed before +5 to +7 points, new ones -2
# 330 groups of Yunkaishan, BioCLIP alone, days held out: no layer 43.6, before 42.1, now 50.0 (photographed
# before +30, new -3).
LEARN_ALPHA, LEARN_THRESHOLD, LEARN_WEIGHT = 1.0, 0.98, 1.5

CONF_LEVELS = ("高", "中", "低")


@dataclass
class GalleryParams:
    """Per-model calibration, read from the model registry's / model.json's "fusion" block.
    Every default is the BioCLIP 2 calibration, so a block that leaves a key out behaves as before.

    Gallery boost: when one of your own identified photos of a species is very similar
    (cosine > s0), add w * (similarity - s0) to that species' log-score. Blind-test choices for
    BioCLIP 2: inside a checklist s0 0.8 / w 5 (2-fold CV); over all plants s0 0.85 / w 40
    (+6 points for species photographed before, -0.6 for species new to you). Models differ in
    their cosine scale, so s0 is per model.

    checklist_temperature divides the checklist logits before the softmax (a sharper model gets
    T > 1 so that "名录内 p >= 0.9" means as much as it does for BioCLIP 2); weight_checklist /
    weight_bioclip replace the fusion weights of those two lists when set; conf_* are the
    thresholds of the 高 / 中 rules (see confidence()).

    learned_min_sim: a learning layer answers only when the group's cosine with the species' row is at
    least this, or with one of its photos open_s0 (see LEARN_THRESHOLD); 0 = no limit (BioCLIP 2: 147 of its 148 answers are above 0.78)."""
    open_s0: float = 0.85
    open_w: float = 40.0
    checklist_s0: float = 0.8
    checklist_w: float = 5.0
    checklist_temperature: float = 1.0
    weight_checklist: float | None = None
    weight_bioclip: float | None = None
    conf_checklist_high: float = 0.9
    conf_checklist_mid: float = 0.5
    conf_bioclip_mid: float = 0.5
    conf_plantnet_mid: float = 0.5
    learned_min_sim: float = 0.0
    calibrated: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> "GalleryParams":
        """From a model.json "fusion" block; unknown keys are ignored, missing ones default."""
        d = d or {}
        kw = {}
        for f in fields(cls):
            if f.name in d and d[f.name] is not None:
                kw[f.name] = bool(d[f.name]) if f.name == "calibrated" else float(d[f.name])
        if kw.get("checklist_temperature", 1.0) <= 0:
            kw.pop("checklist_temperature")
        return cls(**kw)

    def to_dict(self) -> dict:
        return asdict(self)

    def weights(self, base: dict) -> dict:
        """The fusion weights for this model: base (defaults + settings) with the model's own
        checklist / bioclip weights when it has them."""
        out = dict(base)
        if self.weight_checklist is not None:
            out["checklist"] = float(self.weight_checklist)
        if self.weight_bioclip is not None:
            out["bioclip"] = float(self.weight_bioclip)
        return out


def boosted_softmax(logits, gallery_sims, s0, w, temperature: float = 1.0) -> np.ndarray:
    """Checklist source. logits [n] (BioCLIP zero-shot), gallery_sims [n] (-1 when no photo).
    The logits are divided by the model's checklist temperature before the gallery boost."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature or 1.0) \
        + w * np.maximum(np.asarray(gallery_sims) - s0, 0.0)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def open_with_gallery(open_top, archive_log_p, archive_species, gallery_sims, s0, w, k=3) -> list[tuple[str, float]]:
    """BioCLIP source: open-set top-k (name, prob) plus archive species whose look-alike photos
    lift them. archive_log_p are open-set log-probabilities of the archive species."""
    with np.errstate(divide="ignore"):
        cands = {n: float(np.log(p)) for n, p in open_top}
    boosted = archive_log_p + w * np.maximum(np.asarray(gallery_sims) - s0, 0.0)
    for i in np.argsort(-boosted)[:k]:
        cands[archive_species[i]] = max(cands.get(archive_species[i], -1e9), float(boosted[i]))
    best = sorted(cands.items(), key=lambda kv: -kv[1])[:k]
    return [(n, min(float(np.exp(s)), 1.0)) for n, s in best]


def top_k(labels, probs, k) -> list[tuple[str, float]]:
    idx = np.argsort(-probs)[:k]
    return [(labels[i], float(probs[i])) for i in idx]


def fuse(sources: dict[str, list[tuple[str, float]]], key_fn: Callable[[str], str],
         weights: dict | None = None, top_n: int | None = None) -> list[dict]:
    """sources: {source: [(scientific name, prob), ...]} -> merged candidates, best first:
    [{"names": [...], "probs": {src: p}, "ranks": {src: rank}, "score": float}].
    key_fn maps a name to its species key (synonyms share one); call the resolver's prefetch
    for all names first when key_fn needs the network."""
    weights = weights or DEFAULT_WEIGHTS
    keys: dict[str, str] = {}
    merged: dict[str, dict] = {}
    for src, lst in sources.items():
        for rank, (n, p) in enumerate(lst, 1):
            key = keys.get(n)
            if key is None:
                key = keys[n] = key_fn(n)
            c = merged.setdefault(key, {"names": [], "probs": {}, "ranks": {}})
            if n not in c["names"]:
                c["names"].append(n)
            if p > c["probs"].get(src, -1):
                c["probs"][src], c["ranks"][src] = float(p), rank
    for c in merged.values():
        bio = max((weights.get(s, 0.0) * c["probs"][s] for s in BIOCLIP_LISTS if s in c["probs"]), default=0.0)
        c["score"] = bio + sum(weights.get(s, 0.0) * p for s, p in c["probs"].items() if s not in BIOCLIP_LISTS)
    ranked = sorted(merged.values(), key=lambda c: -c["score"])
    return ranked[:top_n] if top_n else ranked


def confidence(best: dict | None, active: Iterable[str] = (),
               params: GalleryParams | None = None) -> tuple[str, bool]:
    """(高 / 中 / 低, whether the rule that decided it is calibrated) for the top candidate.

    Signals measured on the Dapeng / archive blind tests (BioCLIP 2):
      Pl@ntNet top-1 == BioCLIP·名录内 top-1   right 89% / 96%
      Pl@ntNet top-1 == BioCLIP·全库 top-1     right 93% / 81%
      BioCLIP·名录内 top-1 prob >= 0.9          right 90% / 91%
      Pl@ntNet top-1 score >= 0.5           right 91% / 70%
    The thresholds come from the model's calibration (params; BioCLIP 2's when None). `active`: the
    sources that answered. The Bot.CLIP rules are not calibrated; on 100 blind groups (80 Dapeng, 20
    archive; December 2026):
      without Pl@ntNet, Bot.CLIP top-1 == BioCLIP top-1 (either list): the 高 groups are right 85 %
        (41 of 48), as with Pl@ntNet in its place (36 of 42)
      Pl@ntNet top-1 == Bot.CLIP top-1: right 73 % (22 of 30), 1 of 3 when BioCLIP says otherwise: 中
    Baidu, on the 455 groups of the module's text:
      without Pl@ntNet, Baidu top-1 == BioCLIP top-1 (either list): the 高 groups are right 85 / 90 / 89 %
      without BioCLIP, Pl@ntNet top-1 == Baidu top-1: right 87 % (138 of 158)
      the same two when BioCLIP says otherwise was not measured: 中
    A learning layer's answer that comes first without any of these rules: right about 50 % (archive 45 %,
    Yunkaishan 28 of 55), the other 低 groups 15 to 25 %. 中, so that the LLM does not replace it.
    """
    if best is None:
        return "低", True
    gp = params or GalleryParams()
    p, r = best["probs"], best["ranks"]

    def top(s: str) -> bool:
        return r.get(s) == 1

    if top("plantnet") and (top("checklist") or top("bioclip")):
        return "高", True
    if top("checklist") and p["checklist"] >= gp.conf_checklist_high:
        return "高", True
    if "plantnet" not in active and "plantnet" not in r and (top("checklist") or top("bioclip")):
        if top("baidu"):
            return "高", True
        if top("botclip"):
            return "高", False
    if top("plantnet") and top("baidu") and not any(s in active or s in r for s in BIOCLIP_LISTS):
        return "高", True
    if (top("plantnet") and p["plantnet"] >= gp.conf_plantnet_mid) \
            or (top("checklist") and p["checklist"] >= gp.conf_checklist_mid) \
            or (top("bioclip") and p["bioclip"] >= gp.conf_bioclip_mid):
        return "中", True
    if top("baidu") and (top("plantnet") or p["baidu"] >= 0.5):
        return "中", True
    if top("botclip") and (top("plantnet") or p["botclip"] >= 0.5):
        return "中", False
    if top("learned"):
        return "中", False
    return "低", True


UNCALIBRATED_SOURCES = ("botclip", "learned")


def group_calibrated(rule_ok: bool, model_calibrated: bool, active: Iterable[str]) -> bool:
    """A group's confidence counts as calibrated only when its rule is, the BioCLIP model is
    (bioclip-2), and neither Bot.CLIP nor a learning layer contributed. `active` = the sources
    that returned candidates for this group."""
    active = set(active)
    return bool(rule_ok and model_calibrated and not active.intersection(UNCALIBRATED_SOURCES))
