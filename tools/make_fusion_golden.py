"""Build tests/fixtures/fusion_golden.json by running the OLD plant-id fusion code (SPEC 12).

    D:\\plant-id\\.venv\\Scripts\\python.exe tools\\make_fusion_golden.py
        [--legacy-dir D:\\plant-id] [--out tests\\fixtures\\fusion_golden.json]
        [--online]

Runs under the legacy venv (its wcvp.py needs pandas) and imports the legacy `fusion` and `names`
modules unchanged. For every blind-test record in data/eval/{dapeng,archive}/records.json, each
source list is cut to its top 3 (PER_SOURCE) and fused with the legacy code; the fixture stores the
cut source lists, the legacy canonical key of every name, and per source combination the legacy
ranking (top 5 names + scores), the top candidate's probs/ranks and the legacy confidence. It also
stores the legacy same-species / genus key sets (for tools/tune_weights.py), the legacy top-1
accuracy of a few weight settings and of the tune_weights grid, and seeded numeric cases for
boosted_softmax / open_with_gallery. Photo paths are not written.

Only the legacy caches are used (data/gbif_names.json, data/wcvp/index.pkl): GBIF requests are
blocked unless --online, and the legacy caches are never written. plant-id config.json is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_LEGACY = Path(os.environ.get("PBI_LEGACY_DIR") or r"D:\plant-id")
DEFAULT_OUT = ROOT / "tests" / "fixtures" / "fusion_golden.json"
SETS = ("dapeng", "archive")
PER_SOURCE = 3
TOP_STORED = 5
KEEP = ("plantnet", "checklist", "bioclip", "botclip")       # bioclip_plain is an eval-only list
BASE = ("plantnet", "checklist", "bioclip")
CASES = {  # name -> sources it uses (in the record's own order)
    "full": BASE,
    "plantnet+bioclip": ("plantnet", "bioclip"),
    "checklist+bioclip": ("checklist", "bioclip"),
    "full+botclip": BASE + ("botclip",),
}
# legacy tune_weights.GRID, copied so the legacy module (which imports torch) is not needed
GRID = {"plantnet": [0.5, 1.0, 1.5, 2.0, 3.0], "checklist": [0.0, 0.5, 1.0, 1.5, 2.0],
        "bioclip": [0.25, 0.5, 0.7, 1.0]}
ACCURACY_WEIGHTS = [
    {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0},
    {"plantnet": 2.0, "checklist": 1.0, "bioclip": 0.5},
    {"plantnet": 0.5, "checklist": 2.0, "bioclip": 0.25},
    {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0, "botclip": 1.0},
]


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def load_legacy(legacy_dir: Path, online: bool):
    """Import the legacy fusion / names modules with network and cache writes disabled."""
    sys.path.insert(0, str(legacy_dir))
    import names  # noqa: E402  (legacy module)
    import fusion  # noqa: E402  (legacy module)

    misses: set[str] = set()
    names.save = lambda: None            # never write data/gbif_names.json
    if not online:
        def offline_query(name):
            misses.add(name)
            raise RuntimeError("offline: GBIF lookups are disabled while building the golden file")
        names._query = offline_query
    return fusion, names, misses


def hits(names, preds, truth):
    """Legacy eval_folder.hits (copied: importing eval_folder would import torch)."""
    t_sp, t_ge = names.same_species_keys(truth), names.genus_keys(truth)
    keys = [names.same_species_keys(n) for n in preds[:5]]
    top1 = bool(keys) and bool(keys[0] & t_sp)
    top5 = any(k & t_sp for k in keys)
    gen1 = bool(preds) and bool(names.genus_keys(preds[0]) & t_ge)
    return top1, top5, gen1


def accuracy(fusion, names, records, weights):
    """Legacy tune_weights.accuracy (copied, same logic)."""
    ok = 0
    for r in records:
        srcs = {k: v for k, v in r["sources"].items() if k in weights and v}
        preds = [c["names"][0] for c in fusion.fuse(srcs, weights=weights)]
        ok += hits(names, preds, r["species"])[0]
    return ok / len(records)


def cut_sources(rec: dict) -> dict:
    return {k: [[str(n), float(p)] for n, p in v[:PER_SOURCE]]
            for k, v in rec["sources"].items() if k in KEEP}


def numeric_cases(fusion) -> dict:
    """Seeded inputs and legacy outputs for boosted_softmax / open_with_gallery."""
    rng = np.random.default_rng(20261118)
    bs, og = [], []
    for case in range(8):
        n = int(rng.integers(3, 40))
        logits = rng.normal(20.0, 4.0, n)
        sims = rng.uniform(0.3, 1.0, n)
        sims[rng.random(n) < 0.3] = -1.0
        p = fusion.boosted_softmax(logits, sims)
        bs.append({"logits": logits.tolist(), "sims": sims.tolist(),
                   "s0": fusion.CHECKLIST_S0, "w": fusion.CHECKLIST_W, "p": p.tolist()})
    for case in range(8):
        n = int(rng.integers(4, 60))
        species = [f"Archivia sp{i:02d}" for i in range(n)]
        k = 3 if case % 2 == 0 else 5
        probs = np.sort(rng.dirichlet(np.ones(k + 2)))[::-1][:k]
        open_names = [species[int(i)] if rng.random() < 0.4 else f"Openia sp{j}"
                      for j, i in enumerate(rng.integers(0, n, k))]
        open_names = list(dict.fromkeys(open_names))
        open_top = [(nm, float(pp)) for nm, pp in zip(open_names, probs)]
        arch_log_p = rng.normal(-8.0, 3.0, n)
        sims = rng.uniform(0.5, 1.0, n)
        sims[rng.random(n) < 0.4] = -1.0
        out = fusion.open_with_gallery(open_top, arch_log_p, species, sims, k=k)
        og.append({"open_top": [[a, b] for a, b in open_top], "archive_log_p": arch_log_p.tolist(),
                   "species": species, "sims": sims.tolist(), "s0": fusion.OPEN_S0, "w": fusion.OPEN_W,
                   "k": k, "out": [[a, b] for a, b in out]})
    return {"boosted_softmax": bs, "open_with_gallery": og}


def build(legacy_dir: Path, online: bool = False) -> dict:
    fusion, names, misses = load_legacy(legacy_dir, online)
    records_out, cut_sets = [], {}
    all_names: set[str] = set()
    for set_name in SETS:
        path = legacy_dir / "data" / "eval" / set_name / "records.json"
        with open(path, encoding="utf-8") as fh:
            records = json.load(fh)
        cut_sets[set_name] = []
        for i, rec in enumerate(records):
            srcs = cut_sources(rec)
            cut_sets[set_name].append({"species": rec["species"], "sources": srcs})
            all_names.update(n for lst in srcs.values() for n, _ in lst)
            all_names.add(rec["species"])
            cases = {}
            for case, wanted in CASES.items():
                if case != "full" and not all(s in srcs for s in wanted):
                    continue
                case_src = {k: v for k, v in srcs.items() if k in wanted}
                if not case_src:
                    continue
                weights = {**fusion.WEIGHTS, "botclip": 1.0} if "botclip" in wanted else None
                ranked = fusion.fuse(case_src, weights=weights)
                best = ranked[0] if ranked else None
                cases[case] = {
                    "sources": list(case_src),
                    "weights": weights,
                    "n": len(ranked),
                    "top": [[list(c["names"]), c["score"]] for c in ranked[:TOP_STORED]],
                    "best": ({"probs": best["probs"], "ranks": best["ranks"]} if best else None),
                    "confidence": fusion.confidence(best, list(case_src)),
                }
            full_preds = [c["names"][0] for c in fusion.fuse({k: v for k, v in srcs.items() if k in BASE})]
            records_out.append({"set": set_name, "i": i, "species": rec["species"],
                                "in_checklist": rec.get("in_checklist"), "sources": srcs, "cases": cases,
                                "top1_ok": bool(hits(names, full_preds, rec["species"])[0])})
        print(f"{set_name}: {len(records)} records", flush=True)

    ordered = sorted(all_names)
    key_map = {n: names.canonical_key(n) for n in ordered}
    species_keys = {n: sorted(names.same_species_keys(n)) for n in ordered}
    genus_keys = {n: sorted(names.genus_keys(n)) for n in ordered}

    acc = [{"weights": w, "acc": {s: accuracy(fusion, names, cut_sets[s], w) for s in SETS}}
           for w in ACCURACY_WEIGHTS]
    grid = []
    for combo in itertools.product(*GRID.values()):
        w = dict(zip(GRID, combo))
        grid.append((w, {s: accuracy(fusion, names, cut_sets[s], w) for s in SETS}))
    best_w, best_acc = max(grid, key=lambda wr: np.mean(list(wr[1].values())))
    print(f"grid best: {best_w} {best_acc}", flush=True)

    return {
        "schema": 1,
        "generator": "tools/make_fusion_golden.py",
        "legacy": {"dir_name": legacy_dir.name, "fusion_sha1": _sha1(legacy_dir / "fusion.py"),
                   "names_sha1": _sha1(legacy_dir / "names.py"), "weights": fusion.WEIGHTS,
                   "online": online, "gbif_offline_misses": sorted(misses)},
        "per_source": PER_SOURCE,
        "key_map": key_map,
        "species_keys": species_keys,
        "genus_keys": genus_keys,
        "accuracy": acc,
        "grid": {"grid": GRID, "best": {"weights": best_w, "acc": best_acc}},
        "numeric": numeric_cases(fusion),
        "records": records_out,
    }


def dump(obj: dict, out: Path) -> None:
    """One record / map entry per line: readable diffs without a 10k-line file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("{\n")
        items = list(obj.items())
        for n, (k, v) in enumerate(items):
            sep = "," if n < len(items) - 1 else ""
            if k == "records":
                fh.write(f'"{k}": [\n')
                fh.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in v))
                fh.write(f"\n]{sep}\n")
            elif isinstance(v, dict) and k in ("key_map", "species_keys", "genus_keys"):
                fh.write(f'"{k}": {{\n')
                fh.write(",\n".join(f"{json.dumps(a, ensure_ascii=False)}: {json.dumps(b, ensure_ascii=False)}"
                                    for a, b in v.items()))
                fh.write(f"\n}}{sep}\n")
            else:
                fh.write(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}{sep}\n")
        fh.write("}\n")
    json.loads(tmp.read_text(encoding="utf-8"))   # must parse back
    os.replace(tmp, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legacy-dir", type=Path, default=DEFAULT_LEGACY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--online", action="store_true", help="allow GBIF lookups for names missing from the legacy cache")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    golden = build(args.legacy_dir.resolve(), args.online)
    dump(golden, args.out)
    misses = golden["legacy"]["gbif_offline_misses"]
    print(f"wrote {args.out} ({len(golden['records'])} records, {len(golden['key_map'])} names, "
          f"{len(misses)} names not in the legacy GBIF cache)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
