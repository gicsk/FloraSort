"""Pick fusion weights from saved blind-test answers (port of plant-id tune_weights.py).

    .venv-build\\Scripts\\python tools\\tune_weights.py dapeng archive
    .venv-build\\Scripts\\python tools\\tune_weights.py --golden tests\\fixtures\\fusion_golden.json
    .venv-build\\Scripts\\python tools\\tune_weights.py dapeng --grid botclip=0,0.5,1 --per-source 3

Records are a test-set name (data/eval/<name>/records.json under --legacy-dir), a path to a
records.json written by the old eval_folder.py / eval_botai.py, or --golden: the records of
tests/fixtures/fusion_golden.json together with the legacy name keys stored there (fully offline,
reproduces the legacy results exactly).

For every weight combination the top-1 accuracy is computed per test set; the combination with the
best average is reported, plus how each test set does with weights tuned only on the others (a
check that the choice is not over-fitted). Without --golden, names are compared with the app's
NameResolver (bundled WCVP plus the GBIF cache of --home / PBI_HOME); online GBIF lookups follow
that data directory's settings.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Iterable, Protocol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from florasort import fusion  # noqa: E402

DEFAULT_LEGACY = Path(os.environ.get("PBI_LEGACY_DIR") or r"D:\plant-id")
# the legacy grid (botclip can be added with --grid botclip=...)
GRID = {"plantnet": [0.5, 1.0, 1.5, 2.0, 3.0], "checklist": [0.0, 0.5, 1.0, 1.5, 2.0],
        "bioclip": [0.25, 0.5, 0.7, 1.0]}


class Keys(Protocol):
    def canonical_key(self, name: str) -> str: ...
    def same_species_keys(self, name: str) -> set[str]: ...
    def genus_keys(self, name: str) -> set[str]: ...


class GoldenKeys:
    """Name keys recorded from the legacy code in fusion_golden.json (offline)."""

    def __init__(self, golden: dict):
        self.key_map: dict[str, str] = golden.get("key_map") or {}
        self.species: dict[str, list[str]] = golden.get("species_keys") or {}
        self.genus: dict[str, list[str]] = golden.get("genus_keys") or {}

    def canonical_key(self, name: str) -> str:
        return self.key_map.get(name) or "n:" + name

    def same_species_keys(self, name: str) -> set[str]:
        return set(self.species.get(name) or ["n:" + name])

    def genus_keys(self, name: str) -> set[str]:
        return set(self.genus.get(name) or ["n:" + name.split()[0]])

    def prefetch(self, names: Iterable[str]) -> None:
        pass


def hits(preds: list[str], truth: str, keys: Keys) -> tuple[bool, bool, bool]:
    """(top-1, top-5, genus top-1) like the legacy eval_folder.hits."""
    t_sp, t_ge = keys.same_species_keys(truth), keys.genus_keys(truth)
    ks = [keys.same_species_keys(n) for n in preds[:5]]
    top1 = bool(ks) and bool(ks[0] & t_sp)
    top5 = any(k & t_sp for k in ks)
    gen1 = bool(preds) and bool(keys.genus_keys(preds[0]) & t_ge)
    return top1, top5, gen1


def accuracy(records: list[dict], weights: dict, keys: Keys, per_source: int | None = None) -> float:
    """Top-1 accuracy of the fusion with these weights (sources without a weight are left out)."""
    if not records:
        return 0.0
    ok = 0
    for r in records:
        srcs = {k: (v[:per_source] if per_source else v) for k, v in r["sources"].items() if k in weights and v}
        preds = [c["names"][0] for c in fusion.fuse(srcs, keys.canonical_key, weights)]
        ok += hits(preds, r["species"], keys)[0]
    return ok / len(records)


def grid_search(sets: dict[str, list[dict]], grid: dict[str, list[float]], keys: Keys,
                per_source: int | None = None) -> list[tuple[dict, dict[str, float]]]:
    out = []
    for combo in itertools.product(*grid.values()):
        w = dict(zip(grid, combo))
        out.append((w, {n: accuracy(r, w, keys, per_source) for n, r in sets.items()}))
    return out


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def best(results: list[tuple[dict, dict[str, float]]], only: list[str] | None = None) -> tuple[dict, dict[str, float]]:
    """The combination with the best mean accuracy (over `only` sets when given); first wins ties."""
    return max(results, key=lambda wr: _mean(a for n, a in wr[1].items() if only is None or n in only))


def report(results: list[tuple[dict, dict[str, float]]], sets: list[str]) -> list[str]:
    lines = []
    w, acc = best(results)
    lines.append(f"best average: {w} {_pct(acc)}")
    for w2, acc2 in sorted(results, key=lambda wr: -_mean(wr[1].values()))[:8]:
        lines.append(f"   {w2} {_pct(acc2)}")
    if len(sets) > 1:
        for held in sets:
            train = [n for n in sets if n != held]
            w3 = best(results, train)[0]
            acc3 = next(a for ww, a in results if ww == w3)[held]
            lines.append(f"tuned without {held}: {w3} -> {held} top-1 {acc3 * 100:.1f}%")
    return lines


def _pct(acc: dict[str, float]) -> dict[str, float]:
    return {n: round(a * 100, 1) for n, a in acc.items()}


def parse_grid(items: list[str] | None) -> dict[str, list[float]]:
    grid = {k: list(v) for k, v in GRID.items()}
    for item in items or []:
        name, _, values = item.partition("=")
        name = name.strip()
        if name not in fusion.SOURCE_LABELS or not values:
            raise SystemExit(f"bad --grid {item!r}: use <source>=v1,v2,... with source in {list(fusion.SOURCE_LABELS)}")
        grid[name] = [float(x) for x in values.split(",") if x.strip()]
    return grid


def load_sets(specs: list[str], legacy_dir: Path) -> dict[str, list[dict]]:
    sets = {}
    for spec in specs:
        p = Path(spec)
        if not p.suffix:
            p = legacy_dir / "data" / "eval" / spec / "records.json"
        with open(p, encoding="utf-8") as fh:
            sets[spec if not Path(spec).suffix else p.parent.name] = json.load(fh)
    return sets


def golden_sets(golden: dict) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    for r in golden["records"]:
        sets.setdefault(r["set"], []).append({"species": r["species"], "sources": r["sources"]})
    return sets


def resolver_keys(home: str | None):
    """The app's NameResolver for this data directory."""
    from florasort.app import build_context

    ctx = build_context(home, mode="headless")
    if not ctx.names:
        raise SystemExit(f"名称解析不可用：{ctx.unavailable.get('names', '')}")
    return ctx.names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pick fusion weights from saved blind-test answers")
    ap.add_argument("sets", nargs="*", help="test-set names or records.json paths")
    ap.add_argument("--golden", type=Path, help="use tests/fixtures/fusion_golden.json (offline)")
    ap.add_argument("--legacy-dir", type=Path, default=DEFAULT_LEGACY)
    ap.add_argument("--home", help="FloraSort data directory for name lookups (default PBI_HOME)")
    ap.add_argument("--grid", action="append", help="override one source's grid, e.g. botclip=0,0.5,1")
    ap.add_argument("--per-source", type=int, default=0, help="cut each source list to this many (0 = all)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.golden:
        golden = json.loads(args.golden.read_text(encoding="utf-8"))
        sets, keys = golden_sets(golden), GoldenKeys(golden)
        if args.sets:
            sets = {n: r for n, r in sets.items() if n in args.sets}
    else:
        if not args.sets:
            ap.error("give test-set names / records.json paths, or --golden")
        sets, keys = load_sets(args.sets, args.legacy_dir), resolver_keys(args.home)
        names = {x for recs in sets.values() for r in recs for v in r["sources"].values() for x, _ in v}
        names |= {r["species"] for recs in sets.values() for r in recs}
        keys.prefetch(sorted(names))
    grid = parse_grid(args.grid)
    results = grid_search(sets, grid, keys, args.per_source or None)
    for line in report(results, list(sets)):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
