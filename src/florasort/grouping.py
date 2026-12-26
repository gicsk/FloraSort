"""Group photos of the same plant, SPEC 6.1 step 3.

`group_plants` looks at every photo in time order and asks, for each of the last few groups: how
likely is it the same plant? The estimate (a logistic rule) uses the similarity to the photos of the
group (best and mean), the time since its last photo and how many other groups were photographed in
between; the photo joins the most likely group when that is at least the level's probability, else it
starts a new one. Then whole groups are compared in the same way and merged, best pair first. So a
plant stays in one piece when another plant was photographed in between or a shot from another angle
looks different from the one before.

The coefficients (RULES) are fitted on 4,887 photos with known species (the author's archive and a
Dapeng trip), one set per kind of image feature, since similarities differ from model to model.
Checked on 1,404 photos of four unsorted trips whose plants were labelled by eye (332 plants), BioCLIP
2.5, level "normal", against the earlier rule (60 s / 0.6 to the previous photo, at most 6 photos):
surplus groups 135 -> 44, photos in a group of another plant 16 -> 16. By cross-validation over days on
the fitted photos: 757 -> 342 and 36 -> 43. Colour histograms (no BioCLIP; earlier 30 s / 0.8) on the
four trips: 534 -> 153 and 12 -> 48.

`group_photos` is that earlier rule; it stays for BioCLIP models without fitted coefficients.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Callable, NamedTuple, Sequence

import numpy as np

from . import imaging

log = logging.getLogger(__name__)

Similarity = Callable[[int, int], float]


class Rule(NamedTuple):
    """log-odds that a photo (or group) shows the same plant as an earlier group ="""
    best: float         # * highest similarity between their photos
    mean: float         # * mean similarity
    gap: float          # * ln(1 + seconds since the group's last photo)
    between: float      # * number of groups photographed in between
    base: float

    def odds(self, best: float, mean: float, gap_s: float, between: int) -> float:
        return self.best * best + self.mean * mean + self.gap * math.log1p(max(gap_s, 0.0)) \
            + self.between * between + self.base


RULES = {"bioclip-2.5": Rule(5.53, 12.93, -1.12, -3.77, -5.31),
         "bioclip-2": Rule(5.93, 23.11, -1.00, -3.84, -16.22),
         "color": Rule(0.0, 2.57, -1.575, -3.68, 5.93)}
LEVELS = {"loose": 0.85, "normal": 0.93, "strict": 0.97}     # probability needed
MAX_GAP_S, MAX_N = 300, 30
LOOK_BACK = 3           # groups in between, at most
UNTIMED_GAP_S = 30      # without a shooting time (file times say little) photos count as this far apart
OLD_RULE = (60, 0.6, 6)
UNTIMED_PER_GROUP = 3   # photos in a group when none has a shooting time (3.4 on the same trips)
ESTIMATE_GAP_S = 25     # pauses longer than this, counted on six trips, come close to the number of groups


def group_plants(times: list[datetime], vecs: np.ndarray, rule: Rule, level: str = "normal",
                 gap_s: float = MAX_GAP_S, max_n: int = MAX_N, timed: Sequence[bool] | None = None) -> list[list[int]]:
    """Indexes into `times`, grouped; groups (by first photo) and members are in time order. vecs: one
    feature vector per photo; a photo with a zero vector (unreadable) stays alone. timed: False for
    photos whose time is not the shooting time."""
    if not times:
        return []
    p = LEVELS[level]
    need = math.log(p / (1 - p))
    order = sorted(range(len(times)), key=lambda i: times[i])
    x = _unit_rows(vecs)[order]
    blank = ~x.any(axis=1)
    t = [(times[i] - times[order[0]]).total_seconds() for i in order]
    clock = [timed is None or bool(timed[i]) for i in order]

    def pause(a: int, b: int) -> float:
        return t[b] - t[a] if clock[a] and clock[b] else max(t[b] - t[a], UNTIMED_GAP_S)

    groups: list[list[int]] = []
    recent: list[list[int]] = []        # the groups photographed last, latest first
    for i in range(len(order)):
        found = None
        if not blank[i]:
            for n, g in enumerate(recent):
                if t[i] - t[g[-1]] > gap_s or len(g) >= max_n or blank[g[0]]:
                    continue
                s = x[g] @ x[i]
                odds = rule.odds(float(s.max()), float(s.mean()), pause(g[-1], i), n)
                if odds >= need and (found is None or odds > found[0]):
                    found = (odds, g)
        if found:
            g = found[1]
            g.append(i)
            recent = [g] + [r for r in recent if r is not g]
        else:
            g = [i]
            groups.append(g)
            recent = [g] + recent
        del recent[LOOK_BACK + 1:]

    seen: dict[tuple, tuple[float, float]] = {}

    def alike(a: list[int], b: list[int]) -> tuple[float, float]:
        key = (a[0], len(a), b[0], len(b))      # a group only grows
        if key not in seen:
            s = x[a] @ x[b].T
            seen[key] = float(s.max()), float(s.mean())
        return seen[key]

    while True:
        best = None
        for j in range(1, len(groups)):
            b = groups[j]
            for i in range(max(0, j - 1 - LOOK_BACK), j):
                a = groups[i]
                if len(a) + len(b) > max_n or t[b[0]] - t[a[-1]] > gap_s or blank[a[0]] or blank[b[0]]:
                    continue
                odds = rule.odds(*alike(a, b), pause(a[-1], b[0]), j - i - 1)
                if odds >= need and (best is None or odds > best[0]):
                    best = (odds, i, j)
        if best is None:
            return [[order[k] for k in g] for g in groups]
        _, i, j = best
        groups[i] = sorted(groups[i] + groups.pop(j))


def pick_photos(paths: list[str], fps: list[str], k: int) -> tuple[list[str], list[str]]:
    """At most k photos spread evenly over the group: first, middle(s), last."""
    n = len(paths)
    if n <= k:
        return list(paths), list(fps)
    idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    return [paths[i] for i in idx], [fps[i] for i in idx]


def group_photos(times: list[datetime], sim: Similarity, gap_s: float, min_sim: float,
                 max_n: int = 6) -> list[list[int]]:
    """Indexes into `times`, grouped; groups and members are in time order. `sim(a, b)` is only
    evaluated for consecutive photos that are close in time."""
    if not times:
        return []
    order = sorted(range(len(times)), key=lambda i: times[i])
    groups, cur = [], [order[0]]
    for a, b in zip(order, order[1:]):
        close = (times[b] - times[a]).total_seconds() <= gap_s
        if close and len(cur) < max_n and float(sim(a, b)) >= min_sim:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    return groups


def _unit_rows(vecs) -> np.ndarray:
    v = np.asarray(vecs, dtype=np.float32)
    if v.ndim != 2:
        raise ValueError(f"expected a 2-d array of vectors, got shape {v.shape}")
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def cosine(vecs: np.ndarray) -> Similarity:
    """Cosine similarity between rows of `vecs` (rows are normalized; zero rows give 0)."""
    v = _unit_rows(vecs)
    return lambda a, b: float(v[a] @ v[b])


def color_vectors(paths: Sequence[str], hist_fn: Callable[[str], np.ndarray] = imaging.color_hist) -> np.ndarray:
    """One colour histogram per photo, for `group_plants` without BioCLIP (RULES["color"]). An
    unreadable photo gets a zero row: it stays alone."""
    rows: list[np.ndarray | None] = []
    for p in paths:
        try:
            rows.append(np.asarray(hist_fn(p), dtype=np.float32).ravel())
        except Exception as exc:
            log.warning("colour histogram failed for %s: %s", p, exc)
            rows.append(None)
    dim = next((r.size for r in rows if r is not None), 1)
    return np.stack([r if r is not None and r.size == dim else np.zeros(dim, np.float32) for r in rows]) \
        if rows else np.zeros((0, dim), np.float32)


def estimate_groups(times: list[datetime], gap_s: float = MAX_GAP_S, max_n: int = MAX_N, timed=None) -> int:
    """Rough group count from shooting times alone (batch preview). Photos without one (timed False)
    count by the average of six trips: their file times say nothing about the plants."""
    known = [t for i, t in enumerate(times) if timed is None or timed[i]]
    rest = len(times) - len(known)
    return len(group_photos(known, lambda a, b: 1.0, min(gap_s, ESTIMATE_GAP_S), 0.0, max_n)) \
        + math.ceil(rest / min(max_n, UNTIMED_PER_GROUP))
