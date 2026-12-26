"""grouping.py: the plant rule (group_plants), the earlier group_photos, colour histograms, photo choice."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from fakes import make_jpeg
from florasort import grouping

T0 = datetime(2021, 8, 30, 10, 0, 0)


def at(*seconds) -> list[datetime]:
    return [T0 + timedelta(seconds=s) for s in seconds]


def legacy_group_photos(times, emb, gap, min_sim):
    """plant-id identify_folder.group_photos, verbatim."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    groups, cur = [], [order[0]]
    for a, b in zip(order, order[1:]):
        close = (times[b] - times[a]).total_seconds() <= gap
        alike = float(emb[a] @ emb[b]) >= min_sim
        if close and alike and len(cur) < 5:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    return groups


def test_matches_legacy_on_random_data():
    rng = np.random.default_rng(7)
    for trial in range(30):
        n = int(rng.integers(1, 40))
        offsets = np.cumsum(rng.integers(0, 80, n))
        times = at(*[int(x) for x in rng.permutation(offsets)])
        base = rng.standard_normal((n, 16))
        # runs of look-alike photos
        for i in range(1, n):
            if rng.random() < 0.6:
                base[i] = base[i - 1] + 0.3 * rng.standard_normal(16)
        emb = (base / np.linalg.norm(base, axis=1, keepdims=True)).astype(np.float32)
        old = legacy_group_photos(times, emb, 45, 0.6)
        new = grouping.group_photos(times, lambda a, b: float(emb[a] @ emb[b]), 45, 0.6, 5)
        assert new == old
        assert grouping.group_photos(times, grouping.cosine(emb), 45, 0.6) == old


def test_time_gap_similarity_and_max_n():
    same = lambda a, b: 1.0  # noqa: E731
    assert grouping.group_photos(at(0, 10, 100, 140), same, 45, 0.6) == [[0, 1], [2, 3]]
    assert grouping.group_photos(at(0, 45, 90), same, 45, 0.6) == [[0, 1, 2]]           # gap is inclusive
    assert grouping.group_photos(at(0, 1, 2, 3, 4, 5, 6), same, 45, 0.6, max_n=3) == [[0, 1, 2], [3, 4, 5], [6]]
    differ = lambda a, b: 0.59  # noqa: E731
    assert grouping.group_photos(at(0, 1, 2), differ, 45, 0.6) == [[0], [1], [2]]
    assert grouping.group_photos([], same, 45, 0.6) == []
    assert grouping.group_photos(at(5), same, 45, 0.6) == [[0]]


def test_unsorted_input_groups_in_time_order():
    times = at(100, 0, 110, 5)
    assert grouping.group_photos(times, lambda a, b: 1.0, 45, 0.6) == [[1, 3], [0, 2]]


def test_similarity_only_for_close_consecutive_photos():
    calls = []

    def sim(a, b):
        calls.append((a, b))
        return 1.0

    grouping.group_photos(at(0, 10, 1000, 1010, 1020), sim, 45, 0.6, max_n=2)
    assert calls == [(0, 1), (2, 3)]   # (1, 2) too far apart; (3, 4) group already full


def test_cosine_normalizes_and_handles_zero_rows():
    v = np.array([[3.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    s = grouping.cosine(v)
    assert s(0, 1) == pytest.approx(1 / np.sqrt(2))
    assert s(0, 0) == pytest.approx(1.0)
    assert s(0, 2) == 0.0
    with pytest.raises(ValueError):
        grouping.cosine(np.zeros(3))


# -- group_plants -----------------------------------------------------------------------------------------
R25 = grouping.RULES["bioclip-2.5"]


def vecs(*rows) -> np.ndarray:
    """Unit vectors: each row is {plant: weight}; photos of one plant share an axis."""
    v = np.zeros((len(rows), 12), np.float32)
    for i, row in enumerate(rows):
        for axis, w in row.items():
            v[i, axis] = w
    return v


def shots(plants: str, alike=0.8) -> np.ndarray:
    """"AAB" -> similar photos of plant A, A, B (cosine `alike` within a plant, 0 between plants)."""
    n = len(plants)
    v = np.zeros((n, 26 + n), np.float32)
    for i, p in enumerate(plants):
        v[i, ord(p) - 65], v[i, 26 + i] = np.sqrt(alike), np.sqrt(1 - alike)
    return v


def test_plant_photographed_between_two_shots_of_another():
    """A A B A within a minute: A stays in one piece, B is alone."""
    assert grouping.group_plants(at(0, 10, 30, 45), shots("AABA", 0.9), R25) == [[0, 1, 3], [2]]
    # the same plant minutes later: a new stop
    assert grouping.group_plants(at(0, 10, 30, 400), shots("AABA", 0.9), R25) == [[0, 1], [2], [3]]


def test_compared_with_the_whole_group_not_only_the_last_photo():
    """The third photo (another angle) looks like the first, not like the second."""
    v = vecs({0: 1}, {0: .7, 1: .714}, {0: .7, 2: .714})
    assert float(v[1] @ v[2]) < 0.5 < float(v[0] @ v[2])
    assert grouping.group_photos(at(0, 8, 16), grouping.cosine(v), 60, 0.6) == [[0, 1], [2]]
    assert grouping.group_plants(at(0, 8, 16), v, R25) == [[0, 1, 2]]


def test_longer_pauses_need_more_similar_photos():
    v = shots("AA", 0.66)
    assert grouping.group_plants(at(0, 10), v, R25) == [[0, 1]]
    assert grouping.group_plants(at(0, 200), v, R25) == [[0], [1]]
    assert grouping.group_plants(at(0, 200), shots("AA", 0.9), R25) == [[0, 1]]
    assert grouping.group_plants(at(0, 200), shots("AA", 0.9), R25, gap_s=100) == [[0], [1]]


def test_level_and_size_limit():
    v, t = shots("AA", 0.60), at(0, 20)
    assert [len(grouping.group_plants(t, v, R25, lv)) for lv in ("loose", "normal", "strict")] == [1, 2, 2]
    many = grouping.group_plants(at(*range(0, 50, 5)), shots("A" * 10, 0.9), R25, max_n=4)
    assert [len(g) for g in many] == [4, 4, 2] and sorted(sum(many, [])) == list(range(10))


def test_groups_are_merged_when_later_photos_connect_them():
    """The second photo is a close-up unlike the first; the later ones show that both are one plant."""
    v = vecs({0: 1}, {1: 1}, {0: .8, 1: .6}, {0: .6, 1: .8}, {0: .7, 1: .714})
    assert grouping.group_plants(at(0, 6, 12, 18, 24), v, R25) == [[0, 1, 2, 3, 4]]


def test_photos_without_a_shooting_time():
    """Copied files often share one file time: that says nothing about being the same plant."""
    v, t = shots("AB", 0.9), at(0, 0)
    v[1, 0] = 0.55                                      # somewhat similar plants
    assert grouping.group_plants(t, v, R25) == [[0, 1]]
    assert grouping.group_plants(t, v, R25, timed=[False, False]) == [[0], [1]]


def test_order_and_unreadable_photos():
    v = shots("ABAB", 0.9)
    assert grouping.group_plants(at(100, 0, 105, 5), v, R25) == [[1, 3], [0, 2]]
    v[2] = 0                                            # no features: alone, and nothing joins it
    assert grouping.group_plants(at(0, 200, 5, 205), v, R25) == [[0], [2], [1, 3]]
    assert grouping.group_plants([], np.zeros((0, 4)), R25) == []


def test_random_sequences_are_partitioned_and_respect_the_limits():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(1, 60))
        times = at(*[int(x) for x in rng.permutation(np.cumsum(rng.integers(0, 60, n)))])
        v = shots("".join(chr(65 + int(k)) for k in rng.integers(0, 4, n)), 0.85)
        got = grouping.group_plants(times, v, R25, max_n=7)
        assert sorted(sum(got, [])) == list(range(n)) and max(map(len, got)) <= 7
        assert all([times[i] for i in g] == sorted(times[i] for i in g) for g in got)
        assert [times[g[0]] for g in got] == sorted(times[g[0]] for g in got)


def test_color_fallback(tmp_path):
    green = [make_jpeg(tmp_path / f"g{i}.jpg", (60, 150, 50), noise_seed=i) for i in range(3)]
    red = [make_jpeg(tmp_path / f"r{i}.jpg", (200, 40, 50), noise_seed=10 + i) for i in range(2)]
    bad = tmp_path / "b.jpg"
    bad.write_bytes(b"not a jpeg")
    v = grouping.color_vectors([str(p) for p in [*green, bad, *red]])
    assert not v[3].any() and v[0].any()
    rule = grouping.RULES["color"]
    assert grouping.group_plants(at(0, 5, 10, 12, 40, 45), v, rule) == [[0, 1, 2], [3], [4, 5]]
    assert grouping.group_plants(at(0, 100), v[:2], rule) == [[0], [1]]        # far apart in time
    assert grouping.color_vectors([]).shape[0] == 0


def test_pick_photos_spreads_over_the_group():
    paths, fps = [f"p{i}" for i in range(12)], [f"f{i}" for i in range(12)]
    assert grouping.pick_photos(paths, fps, 5)[1] == ["f0", "f3", "f6", "f8", "f11"]
    assert grouping.pick_photos(paths[:5], fps[:5], 5) == (paths[:5], fps[:5])


def test_estimate_groups():
    assert grouping.estimate_groups(at(0, 10, 20, 100, 105)) == 2
    assert grouping.estimate_groups(at(*range(0, 12)), max_n=5) == 3
    assert grouping.estimate_groups(at(0, 10, 20), gap_s=5) == 3
    assert grouping.estimate_groups([]) == 0
    # copied photos without EXIF, file times a second apart: not one plant, and not one plant each
    assert grouping.estimate_groups(at(*range(32)), timed=[False] * 32) == 11
    assert grouping.estimate_groups(at(0, 5, 100, 101), timed=[True, True, True, False]) == 3
