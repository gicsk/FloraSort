"""Build src/florasort/resources/family_zh.json: WCVP family (APG IV / PPG I) Latin name -> Chinese name.

The family list comes from the bundled WCVP database (tools/make_wcvp_db.py; only names ending in
"-aceae", which drops WCVP placeholders such as "Incertae_sedis"). Chinese names are taken, first
source wins, from:

  0. ``OVERRIDES`` below      a few hand-checked corrections of variant spellings
  1. ``taxonclean.json``     legacy BotAI TaxonClean cache, ``family`` / ``family_zh`` (--legacy-dir);
                             Chinese checklist names (FOC / Species 2000 China), majority vote
  2. ``zh_names.json``       legacy plant-id cache {sci: cn} (from iNaturalist), family entries only
  3. ``archive_index.csv``   legacy archive index, ``family_folder`` like "兰科 Orchidaceae"
  4. the existing output file (so re-runs without the legacy data keep earlier results)
  5. iNaturalist ``/v1/taxa`` (locale zh-CN): one paged listing of all Plantae families, then one
     query per still-missing family; at most 1 request/second; responses cached in --inat-cache

TaxonClean goes before the iNaturalist-derived zh_names cache because the latter has a few
non-standard names (e.g. Lythraceae -> 石榴科 instead of 千屈菜科, Daphniphyllaceae -> 交让木科).

Only names that look like a Chinese family name ("…科") are accepted. Conserved alternative names
(Compositae, Leguminosae, …) are added as extra keys with the Chinese name of their APG family.
The output is a flat JSON object sorted by key; families without a Chinese name are omitted.

Usage:
    python tools/make_family_zh.py [--db data_bundled/wcvp.sqlite] [--legacy-dir <plant-id>] [--no-inat]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data_bundled" / "wcvp.sqlite"
DEFAULT_OUT = ROOT / "src" / "florasort" / "resources" / "family_zh.json"
DEFAULT_INAT_CACHE = ROOT / "data_bundled" / "inat_family_cache.json"

INAT_TAXA = "https://api.inaturalist.org/v1/taxa"
INAT_PLANTAE = 47126
USER_AGENT = "FloraSort-build/1.0"
MIN_INTERVAL_S = 1.05

# ICN Art. 18.5/18.6 conserved alternative family names -> APG family
ALIASES = {"Compositae": "Asteraceae", "Cruciferae": "Brassicaceae", "Gramineae": "Poaceae",
           "Guttiferae": "Clusiaceae", "Labiatae": "Lamiaceae", "Leguminosae": "Fabaceae",
           "Palmae": "Arecaceae", "Papilionaceae": "Fabaceae", "Umbelliferae": "Apiaceae"}

# Standard names (Flora of China / 中国植物志) where a source above uses a variant spelling
OVERRIDES = {"Calycanthaceae": "蜡梅科"}

CJK = "\u4e00-\u9fff"
CN_FAMILY = re.compile(f"^[{CJK}]{{1,12}}科$")
CN_FAMILY_ALT = re.compile(rf"^([{CJK}]{{1,12}}科)\s*[(（][^)）]*[)）]$")  # "隐瓣藤科(胶藤科)"
LATIN_FAMILY = re.compile(r"^[A-Z][a-z]+aceae$")
FAMILY_DIR = re.compile(rf"^(?:[IVX]+\s+)?(?P<cn>[{CJK}]+科)\s*(?P<latin>[A-Z][a-z]+)?")  # = names.parse


def wcvp_families(db: Path) -> list[str]:
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT DISTINCT family FROM taxon ORDER BY family").fetchall()
        return [r[0] for r in rows if LATIN_FAMILY.match(r[0])]
    finally:
        con.close()


def _valid(cn: object) -> str:
    cn = str(cn or "").strip()
    if m := CN_FAMILY_ALT.match(cn):
        cn = m.group(1)
    return cn if CN_FAMILY.match(cn) else ""


def _latin(name: str, families: set[str]) -> str:
    """APG family for a Latin family name (direct or via a conserved alternative name), else ''."""
    name = name.strip()
    if name in families:
        return name
    alt = ALIASES.get(name, "")
    return alt if alt in families else ""


def _majority(votes: dict[str, collections.Counter]) -> dict[str, str]:
    return {fam: c.most_common(1)[0][0] for fam, c in votes.items() if c}


def from_zh_names(path: Path, families: set[str]) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: cn for k, v in data.items() if k in families and (cn := _valid(v))}


def from_taxonclean(path: Path, families: set[str]) -> dict[str, str]:
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for rec in json.loads(path.read_text(encoding="utf-8")).values():
        if not isinstance(rec, dict):
            continue
        fam, cn = _latin(str(rec.get("family") or ""), families), _valid(rec.get("family_zh"))
        if fam and cn:
            votes[fam][cn] += 1
    return _majority(votes)


def from_archive_index(path: Path, families: set[str]) -> dict[str, str]:
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            m = FAMILY_DIR.match((row.get("family_folder") or "").strip())
            if not m or not m.group("latin"):
                continue
            fam, cn = _latin(m.group("latin"), families), _valid(m.group("cn"))
            if fam and cn:
                votes[fam][cn] += 1
    return _majority(votes)


def from_existing(path: Path, families: set[str]) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: cn for k, v in data.items() if k in families and (cn := _valid(v))}


class INatFamilies:
    """Chinese family names from iNaturalist with a polite rate limit and a JSON response cache."""

    def __init__(self, cache_path: Path, refresh: bool = False, timeout: float = 60):
        import requests  # noqa: PLC0415  (only needed when iNat is used)

        self.cache_path = cache_path
        self.cache: dict = {"bulk": None, "single": {}}
        if cache_path.exists() and not refresh:
            try:
                self.cache.update(json.loads(cache_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.timeout = timeout
        self._last = 0.0
        self.requests = 0

    def _get(self, params: dict) -> dict:
        wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            self._last = time.monotonic()
            self.requests += 1
            r = self.session.get(INAT_TAXA, params=params, timeout=self.timeout)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return r.json()

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_name(self.cache_path.name + ".tmp")
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def bulk(self) -> dict[str, str]:
        """{family: preferred zh-CN common name ('' if none)} for all active Plantae families."""
        if self.cache.get("bulk") is None:
            out: dict[str, str] = {}
            page = 1
            while True:
                d = self._get({"taxon_id": INAT_PLANTAE, "rank": "family", "is_active": "true",
                               "locale": "zh-CN", "per_page": 200, "page": page,
                               "order_by": "id", "order": "asc"})
                for t in d.get("results", []):
                    if t.get("rank") == "family" and t.get("name"):
                        out[t["name"]] = t.get("preferred_common_name") or ""
                if page * 200 >= d.get("total_results", 0) or not d.get("results"):
                    break
                page += 1
            self.cache["bulk"] = out
            self._save()
        return self.cache["bulk"]

    def single(self, family: str) -> str:
        """Same rules as legacy names.chinese_name(sci, rank='family'), cached ('' cached too)."""
        if family not in self.cache["single"]:
            d = self._get({"q": family, "rank": "family", "locale": "zh-CN", "per_page": 5,
                           "is_active": "any"})
            zh = ""
            for t in d.get("results", []):
                if t.get("name") == family or t.get("matched_term") == family:
                    zh = t.get("preferred_common_name") or ""
                    break
            self.cache["single"][family] = zh
            self._save()
        return self.cache["single"][family]


def build(families: list[str], legacy_dir: Path | None, existing: Path | None, inat: INatFamilies | None,
          log=print) -> tuple[dict[str, str], dict]:
    fam_set = set(families)
    sources: list[tuple[str, dict[str, str]]] = [
        ("override", {f: cn for f, cn in OVERRIDES.items() if f in fam_set})]
    if legacy_dir:
        data = legacy_dir / "data"
        for label, fn, path in (("taxonclean", from_taxonclean, data / "taxonclean.json"),
                                ("zh_names", from_zh_names, data / "zh_names.json"),
                                ("archive", from_archive_index, data / "archive_index.csv")):
            if path.exists():
                sources.append((label, fn(path, fam_set)))
            else:
                log(f"跳过 {label}：找不到 {path}")
    if existing and existing.exists():
        sources.append(("existing", from_existing(existing, fam_set)))

    result: dict[str, str] = {}
    origin: dict[str, str] = {}
    conflicts: list[tuple[str, str, str, str]] = []
    for label, names in sources:
        for fam, cn in names.items():
            if fam not in result:
                result[fam], origin[fam] = cn, label
            elif result[fam] != cn and label != "existing":
                conflicts.append((fam, result[fam], cn, label))

    bulk: dict[str, str] | None = None
    if inat is not None:
        try:
            bulk = inat.bulk()
        except Exception as e:  # noqa: BLE001 - offline: keep what the local sources gave
            log(f"iNaturalist 不可用，跳过在线补全：{e}")
    if inat is not None and bulk is not None:
        for fam in families:
            if fam not in result and (cn := _valid(bulk.get(fam))):
                result[fam], origin[fam] = cn, "inat"
        missing = [f for f in families if f not in result]
        log(f"已合并 iNat 科名列表；仍缺 {len(missing)} 个科，逐个查询（约 {len(missing) * MIN_INTERVAL_S:.0f} s）")
        for i, fam in enumerate(missing, 1):
            try:
                cn = _valid(inat.single(fam))
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                log(f"  iNat 查询失败 {fam}: {e}")
                continue
            if cn:
                result[fam], origin[fam] = cn, "inat"
            if i % 50 == 0:
                log(f"  {i}/{len(missing)}")

    out = {fam: result[fam] for fam in families if fam in result}
    for alias, fam in ALIASES.items():
        if fam in out:
            out[alias] = out[fam]
    report = {
        "wcvp_families": len(families),
        "with_chinese": sum(1 for f in families if f in result),
        "aliases": sum(1 for a in ALIASES if a in out),
        "by_source": dict(collections.Counter(origin[f] for f in families if f in origin)),
        "missing": [f for f in families if f not in result],
        "conflicts": [{"family": f, "kept": a, "other": b, "other_source": s} for f, a, b, s in conflicts],
        "inat_requests": inat.requests if inat else 0,
    }
    return dict(sorted(out.items())), report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build resources/family_zh.json (WCVP family -> Chinese name)")
    ap.add_argument("--db", default=str(DEFAULT_DB), help=f"bundled WCVP SQLite (default: {DEFAULT_DB})")
    ap.add_argument("--legacy-dir", default=os.environ.get("PBI_LEGACY_DIR"),
                    help="legacy plant-id folder with data/zh_names.json etc. (default: env PBI_LEGACY_DIR)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"output JSON (default: {DEFAULT_OUT})")
    ap.add_argument("--no-inat", action="store_true", help="do not query iNaturalist")
    ap.add_argument("--inat-cache", default=str(DEFAULT_INAT_CACHE), help="iNaturalist response cache")
    ap.add_argument("--refresh-inat", action="store_true", help="ignore the iNaturalist cache")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    db = Path(args.db)
    if not db.is_file():
        ap.error(f"找不到 {db}；先运行 tools/make_wcvp_db.py")
    families = wcvp_families(db)
    out = Path(args.out)
    inat = None if args.no_inat else INatFamilies(Path(args.inat_cache), refresh=args.refresh_inat)

    def log(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    mapping, report = build(families, Path(args.legacy_dir) if args.legacy_dir else None, out, inat, log)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(mapping, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    report["out"] = str(out)
    report["entries"] = len(mapping)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
