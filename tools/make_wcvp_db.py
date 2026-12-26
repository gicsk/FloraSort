"""Build the bundled WCVP name database (data_bundled/wcvp.sqlite) from Kew's wcvp_names.csv.

Source: World Checklist of Vascular Plants, https://sftp.kew.org/pub/data-repositories/WCVP/wcvp.zip
(CC BY 3.0, cite Govaerts R (ed.), WCVP, https://doi.org/10.34885/egs6-cp24).

Usage:
    python tools/make_wcvp_db.py --csv <path>/wcvp_names.csv [--out data_bundled/wcvp.sqlite]

Only Species and the five infraspecific ranks the legacy plant-id index kept are stored, so that
``names.wcvp.Wcvp.lookup`` can reproduce the legacy ``wcvp.lookup`` exactly.

Layout (schema 1)::

    taxon(id INTEGER PRIMARY KEY,   -- plant_name_id
          name TEXT NOT NULL,       -- taxon_name, e.g. "Ficus hirta", "Abrus pulchellus subsp. cantoniensis"
          rank INTEGER NOT NULL,    -- RANK_CODES
          status INTEGER NOT NULL,  -- STATUS_CODES
          family TEXT NOT NULL,     -- APG IV / PPG I family as given by WCVP
          genus TEXT NOT NULL,
          accepted_id INTEGER,      -- accepted_plant_name_id, NULL when empty (may point outside the table)
          parent_id INTEGER,        -- parent_plant_name_id, NULL when empty (species for infraspecific taxa)
          homotypic INTEGER NOT NULL,  -- 1 when homotypic_synonym == "T", else 0
          ord INTEGER NOT NULL)     -- 0-based data-row position in the CSV (tie-break, see below)
    INDEX idx_taxon_name ON taxon(name)
    meta(key TEXT PRIMARY KEY, value TEXT)   -- schema, rank_codes / status_codes (JSON), counts, source, citation

Integer codes (also stored as JSON in meta, which is the authority if they ever change):

    rank:   1 Species, 2 Subspecies, 3 Variety, 4 Subvariety, 5 Form, 6 Subform
    status: 0 Accepted, 1 Synonym, 2 Orthographic, 3 Illegitimate, 4 Invalid, 5 Unplaced,
            6 Artificial Hybrid, 7 Local Biotype, 8 Misapplied, 9 Provisionally Accepted;
            statuses unknown to this script get codes >= 100 (recorded in meta.status_codes).

Note for lookup code: the legacy preference order is NOT the status code itself; it is
Accepted 0, Synonym 1, Orthographic 2, Illegitimate 3, Invalid 3, anything else 9. Rows with an
equal preference are resolved by CSV order (legacy took ``min`` over lists built in CSV order), so
read candidate rows with ``ORDER BY ord``; ~2% of multi-row names (ambiguous heterotypic synonyms
such as "Abies rinzii") resolve differently otherwise. ``lookup()`` below is the reference port.
Open the file read-only, e.g. ``sqlite3.connect(Path(db).as_uri() + "?mode=ro&immutable=1", uri=True)``.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# The builder itself lives in the app package (names.wcvp.build_db, one copy only); this script adds
# the command line, the reference lookup below and a smoke check. The other names are re-exported.
from florasort.names.wcvp import COLUMNS, RANK_CODES, SCHEMA_VERSION, STATUS_CODES, build_db  # noqa: E402,F401

DEFAULT_OUT = ROOT / "data_bundled" / "wcvp.sqlite"


# ---- reference lookup (SQL port of legacy plant-id wcvp.lookup; names/wcvp.py should match it) ----
_PREFERENCE = {"Accepted": 0, "Synonym": 1, "Orthographic": 2, "Illegitimate": 3, "Invalid": 3}


def read_status_names(con: sqlite3.Connection) -> dict[int, str]:
    """{code: status} from the meta table (falls back to this script's STATUS_CODES)."""
    row = con.execute("SELECT value FROM meta WHERE key = 'status_codes'").fetchone()
    codes = json.loads(row[0]) if row else STATUS_CODES
    return {v: k for k, v in codes.items()}


def lookup(con: sqlite3.Connection, name: str, status_names: dict[int, str] | None = None) -> dict | None:
    """Accepted species for ``name`` (synonyms resolved, accepted infraspecific taxa walked up to the
    species): {"id","name","family","genus","status_in"} or None. Same preference order as legacy;
    ties go to the earliest CSV row (``ORDER BY ord`` + ``min``), as in legacy.
    """
    status_names = status_names or read_status_names(con)  # pass it in when calling in a loop
    rows = con.execute("SELECT id, status, accepted_id, homotypic FROM taxon WHERE name = ? ORDER BY ord",
                       (name.strip(),)).fetchall()
    if not rows:
        return None
    genus, epithet = (name.split() + [""])[:2]
    cache: dict[int, tuple | None] = {}

    def rec(pid: int) -> tuple | None:  # (id, name, rank, status, family, genus, accepted_id, parent_id)
        if pid not in cache:
            cache[pid] = con.execute("SELECT id, name, rank, status, family, genus, accepted_id, parent_id "
                                     "FROM taxon WHERE id = ?", (pid,)).fetchone()
        return cache[pid]

    def preference(row: tuple) -> tuple:
        pid, status, acc, homotypic = row
        acc_rec = rec(acc or pid)
        acc_parts = acc_rec[1].split() if acc_rec else []
        same_stem = len(acc_parts) > 1 and acc_parts[1][:5] == epithet[:5]
        same_genus = bool(acc_parts) and acc_parts[0] == genus
        return (_PREFERENCE.get(status_names.get(status, ""), 9), not homotypic, not same_stem, not same_genus)

    pid, status, acc, _ = min(rows, key=preference)
    status_s = status_names.get(status, "")
    if status_s != "Accepted" and not acc:
        return None
    r = rec(pid if status_s == "Accepted" else acc)
    for _ in range(10):  # walk an accepted infraspecific taxon up to its species
        if not r or r[2] == RANK_CODES["Species"] or r[7] is None:
            break
        parent = rec(r[7])
        if parent is None:
            break
        r = parent
    if not r:
        return None
    return {"id": r[0], "name": r[1], "family": r[4], "genus": r[5], "status_in": status_s}


def _check(db: Path) -> dict:
    """Smoke check on the built file: Schefflera heptaphylla -> Heptapleurum heptaphyllum."""
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {n: lookup(con, n) for n in ("Schefflera heptaphylla", "Ficus hirta", "Callerya reticulata")}
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build data_bundled/wcvp.sqlite from WCVP wcvp_names.csv")
    ap.add_argument("--csv", default=os.environ.get("PBI_WCVP_CSV"),
                    help="path to wcvp_names.csv or Kew's wcvp.zip (default: env PBI_WCVP_CSV)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"output SQLite (default: {DEFAULT_OUT})")
    args = ap.parse_args(argv)
    if not args.csv:
        ap.error("需要 --csv（或环境变量 PBI_WCVP_CSV）指向 wcvp_names.csv")
    names_csv = Path(args.csv)
    if not names_csv.is_file():
        ap.error(f"找不到 {names_csv}")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    last = [0.0]

    def progress(done: int, total: int) -> None:
        if time.monotonic() - last[0] >= 2 or done >= total:
            last[0] = time.monotonic()
            print(f"  {done / max(total, 1):6.1%}", file=sys.stderr, flush=True)

    try:
        stats = build_db(names_csv, Path(args.out), progress)
    except ValueError as exc:          # a file that is not WCVP's wcvp_names.csv
        print(exc, file=sys.stderr)
        return 1
    stats["check"] = _check(Path(args.out))
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
