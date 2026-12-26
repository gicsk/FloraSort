"""World Checklist of Vascular Plants (Kew): accepted names and APG IV families, read from the
bundled SQLite file (data_bundled/wcvp.sqlite, built by ``build_db`` / tools/make_wcvp_db.py).

``Wcvp.lookup`` reproduces the legacy plant-id ``wcvp.lookup`` exactly: same preference order
among the rows of a name, ties resolved by CSV order (column ``ord``), accepted infraspecific taxa
walked up to their species.

Source: https://sftp.kew.org/pub/data-repositories/WCVP/ (CC BY 3.0; cite Govaerts R (ed.),
WCVP: World Checklist of Vascular Plants, https://doi.org/10.34885/egs6-cp24).
"""
from __future__ import annotations

import contextlib
import csv
import datetime as _dt
import hashlib
import io
import json
import logging
import os
import sqlite3
import threading
import time
import zipfile
from pathlib import Path
from typing import IO, Callable, Iterator

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
RANK_CODES: dict[str, int] = {"Species": 1, "Subspecies": 2, "Variety": 3, "Subvariety": 4,
                              "Form": 5, "Subform": 6}
STATUS_CODES: dict[str, int] = {"Accepted": 0, "Synonym": 1, "Orthographic": 2, "Illegitimate": 3,
                                "Invalid": 4, "Unplaced": 5, "Artificial Hybrid": 6,
                                "Local Biotype": 7, "Misapplied": 8, "Provisionally Accepted": 9}
COLUMNS = ("plant_name_id", "taxon_rank", "taxon_status", "family", "genus", "taxon_name",
           "accepted_plant_name_id", "parent_plant_name_id", "homotypic_synonym")
# Legacy preference among the rows of one name (NOT the status code itself); anything else is 9.
_PREFERENCE = {"Accepted": 0, "Synonym": 1, "Orthographic": 2, "Illegitimate": 3, "Invalid": 3}
_MEMO_MAX = 200_000
_NUMERIC_META = ("schema", "rows", "csv_rows", "families", "source_size")

DDL = """
CREATE TABLE taxon(
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    rank INTEGER NOT NULL,
    status INTEGER NOT NULL,
    family TEXT NOT NULL,
    genus TEXT NOT NULL,
    accepted_id INTEGER,
    parent_id INTEGER,
    homotypic INTEGER NOT NULL,
    ord INTEGER NOT NULL
);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
"""


def name_words(name: str) -> list[str]:
    """The words of a scientific name in lower case, without the hybrid sign."""
    return [w for w in name.lower().replace("×", " ").split() if w != "x"]


def begins(words: list[str], typed: list[str]) -> bool:
    return len(words) >= len(typed) and all(a.startswith(b) for a, b in zip(words, typed))


class Wcvp:
    """Read-only queries on wcvp.sqlite. ``available`` is False when the file is missing or broken
    (every query then returns None / [])."""

    def __init__(self, db_path: Path):
        self.path = Path(db_path)
        self.available = False
        self._con: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._memo: dict[str, dict | None] = {}
        self._status_names: dict[int, str] = {v: k for k, v in STATUS_CODES.items()}
        self._rank_species = RANK_CODES["Species"]
        if not self.path.is_file():
            log.warning("WCVP database not found: %s", self.path)
            return
        try:
            uri = self.path.resolve().as_uri() + "?mode=ro&immutable=1"
            con = sqlite3.connect(uri, uri=True, check_same_thread=False)
            row = con.execute("SELECT value FROM meta WHERE key = 'status_codes'").fetchone()
            if row:
                self._status_names = {int(v): k for k, v in json.loads(row[0]).items()}
            row = con.execute("SELECT value FROM meta WHERE key = 'rank_codes'").fetchone()
            if row:
                self._rank_species = int(json.loads(row[0]).get("Species", 1))
            con.execute("SELECT 1 FROM taxon LIMIT 1").fetchone()
        except (sqlite3.Error, ValueError) as exc:
            log.error("cannot open WCVP database %s: %s", self.path, exc)
            return
        self._con = con
        self.available = True

    # -- queries -----------------------------------------------------------------------------------
    def lookup(self, name: str) -> dict | None:
        """Accepted species for a name (synonyms resolved): {"id","name","family","genus","status_in"}
        or None when WCVP has no usable record. ``id`` is the WCVP plant_name_id as a string (as in
        legacy, so keys like "w:" + id stay identical)."""
        name = (name or "").strip()
        if not name or self._con is None:
            return None
        if name in self._memo:
            hit = self._memo[name]
            return dict(hit) if hit else None
        with self._lock:
            try:
                hit = self._lookup(name)
            except sqlite3.Error as exc:
                log.warning("WCVP lookup failed for %r: %s", name, exc)
                return None
        if len(self._memo) >= _MEMO_MAX:
            self._memo.clear()
        self._memo[name] = hit
        return dict(hit) if hit else None

    def _lookup(self, name: str) -> dict | None:
        con = self._con
        rows = con.execute("SELECT id, status, accepted_id, homotypic FROM taxon WHERE name = ? ORDER BY ord",
                           (name,)).fetchall()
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
            return (_PREFERENCE.get(self._status_names.get(status, ""), 9), not homotypic,
                    not same_stem, not same_genus)

        pid, status, acc, _ = min(rows, key=preference)   # min keeps the first (CSV-order) row on ties
        status_s = self._status_names.get(status, "")
        if status_s != "Accepted" and not acc:
            return None
        r = rec(pid if status_s == "Accepted" else acc)
        for _ in range(10):  # walk an accepted infraspecific taxon up to its species
            if not r or r[2] == self._rank_species or r[7] is None:
                break
            parent = rec(r[7])
            if parent is None:
                break
            r = parent
        if not r:
            return None
        return {"id": str(r[0]), "name": r[1], "family": r[4], "genus": r[5], "status_in": status_s}

    def genus_family(self, genus: str) -> str:
        """Family of a genus, "" when WCVP has no species in it. A genus name can stand in more than one
        family (old homonyms): the one of its accepted species counts."""
        genus = (genus or "").strip()
        if not genus or self._con is None:
            return ""
        with self._lock:
            row = self._con.execute(
                "SELECT family FROM taxon WHERE name >= ? AND name < ? AND genus = ? AND family <> '' "
                "GROUP BY family ORDER BY SUM(status = 0) DESC, COUNT(*) DESC LIMIT 1",
                (genus + " ", genus + "!", genus)).fetchone()
        return row[0] if row else ""

    def suggest(self, prefix: str, limit: int = 10) -> list[dict]:
        """Names starting with ``prefix`` (at least 3 characters), accepted names first:
        [{"name","status","family"}]."""
        prefix = " ".join((prefix or "").split())
        if len(prefix) < 3 or self._con is None:
            return []
        prefix = prefix[0].upper() + prefix[1:]
        limit = max(1, min(int(limit), 50))
        with self._lock:
            rows = self._con.execute(
                "SELECT name, status, family FROM taxon WHERE name >= ? AND name < ? ORDER BY name LIMIT ?",
                (prefix, prefix + "\U0010ffff", limit * 5)).fetchall()
        best: dict[str, tuple] = {}
        for name, status, family in rows:
            if name not in best or (best[name][0] != 0 and status == 0):
                best[name] = (status, family)
        ordered = sorted(best.items(), key=lambda kv: (kv[1][0] != 0, kv[0]))[:limit]
        return [{"name": n, "status": self._status_names.get(s, ""), "family": f} for n, (s, f) in ordered]

    def search(self, words: list[str], limit: int = 50) -> list[str]:
        """Species (hybrids too) whose words begin with these, e.g. ["ery", "aus"]; accepted names first."""
        if self._con is None or not words or len(words[0]) < 2 or any(c in w for w in words for c in "%_"):
            return []
        rows = []
        for first in (words[0].capitalize(), "× " + words[0].capitalize()):         # hybrid genera: "× Fatshedera lizei"
            sql, args = "SELECT name, status FROM taxon WHERE name >= ? AND name < ? AND rank = ?", [first, first + "\U0010ffff", self._rank_species]
            if len(words) > 1:
                sql, args = sql + " AND name LIKE ?", [*args, f"{first}% {words[1]}%"]
            with self._lock:
                rows += self._con.execute(sql + " ORDER BY name LIMIT 2000", args).fetchall()
        best: dict[str, int] = {}
        for name, status in rows:
            if begins(name_words(name), words):
                best[name] = min(status, best.get(name, status))
        return sorted(best, key=lambda n: (best[n] != 0, n))[:limit]

    def meta(self) -> dict:
        """The meta table (version, citation, license, counts) with JSON values decoded."""
        if self._con is None:
            return {}
        with self._lock:
            rows = self._con.execute("SELECT key, value FROM meta").fetchall()
        out = {}
        for k, v in rows:
            try:
                decode = bool(v) and (v[:1] in "[{" or k in _NUMERIC_META)
                out[k] = json.loads(v) if decode else v
            except ValueError:
                out[k] = v
        return out

    def close(self) -> None:
        with self._lock:
            if self._con is not None:
                self._con.close()
                self._con = None
                self.available = False


# ---- build (the only copy: tools/make_wcvp_db.py calls this) -------------------------------------
def _int_or_none(text: str) -> int | None:
    return int(text) if text else None


def _readme_meta(names_csv: Path) -> dict[str, str]:
    """Version / citation from README_WCVP.xlsx next to the CSV (optional)."""
    readme = names_csv.with_name("README_WCVP.xlsx")
    if not readme.exists():
        return {}
    try:
        import openpyxl

        wb = openpyxl.load_workbook(readme, read_only=True)
        lines = []
        for row in wb.worksheets[0].iter_rows(max_row=20, values_only=True):
            lines.extend(str(v).strip() for v in row if v is not None)
        wb.close()
    except Exception:  # noqa: BLE001 - metadata is a nice-to-have
        return {}
    out: dict[str, str] = {}
    for text in lines:
        if text.startswith("Govaerts R") and "citation" not in out:
            out["citation"] = text
        elif text.startswith(("http://creativecommons.org", "https://creativecommons.org")):
            out.setdefault("license", text)
        elif text.lower().startswith("version"):
            out.setdefault("wcvp_version", text.split(None, 1)[-1].strip().strip('"'))
        elif text.lower().startswith("extracted"):
            out.setdefault("wcvp_extracted", text.split(":", 1)[-1].strip())
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _open_names(names_csv: Path) -> Iterator[tuple[IO[bytes], int]]:
    """Binary stream + size of wcvp_names.csv, read directly or from inside Kew's wcvp.zip."""
    if names_csv.suffix.lower() == ".zip":
        with zipfile.ZipFile(names_csv) as zf:
            info = next((i for i in zf.infolist() if Path(i.filename).name == "wcvp_names.csv"), None)
            if info is None:
                raise ValueError(f"{names_csv} 里没有 wcvp_names.csv")
            with zf.open(info) as fh:
                yield fh, info.file_size
    else:
        with open(names_csv, "rb") as fh:
            yield fh, names_csv.stat().st_size


def build_db(names_csv: Path, out: Path, progress: Callable[[int, int], None] | None = None) -> dict:
    """Stream ``wcvp_names.csv`` ('|' separated, QUOTE_NONE) into a compact SQLite file at ``out``,
    keeping Species and the five infraspecific ranks (Subspecies, Variety, Subvariety, Form,
    Subform). ``names_csv`` may also be Kew's ``wcvp.zip``. Writes ``out.tmp`` first and replaces
    ``out`` atomically. ``progress(bytes_read, total_bytes)`` is called every 50k rows. Returns
    build statistics (also stored in the meta table)."""
    names_csv, out = Path(names_csv), Path(out)
    total = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    for p in (tmp, Path(str(tmp) + "-journal")):
        if p.exists():
            p.unlink()

    status_codes = dict(STATUS_CODES)
    rank_counts = {r: 0 for r in RANK_CODES}
    status_counts: dict[str, int] = {}
    families: set[str] = set()
    n_rows = n_kept = 0
    t0 = time.monotonic()

    con = sqlite3.connect(tmp)
    try:
        con.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-200000;"
                          "PRAGMA temp_store=MEMORY;" + DDL)
        csv.field_size_limit(1 << 30)
        with _open_names(names_csv) as (raw, total):
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
            reader = csv.reader(text, delimiter="|", quoting=csv.QUOTE_NONE)
            header = next(reader)
            try:
                ix = [header.index(c) for c in COLUMNS]
            except ValueError as e:
                raise ValueError(f"wcvp_names.csv 缺少必需的列：{e}") from e
            width = max(ix) + 1
            batch: list[tuple] = []
            for row in reader:
                n_rows += 1
                if len(row) < width:
                    continue
                pid, rank, status, family, genus, name, acc, parent, homotypic = (row[i] for i in ix)
                rank_code = RANK_CODES.get(rank)
                if rank_code is None:
                    continue
                code = status_codes.get(status)
                if code is None:  # future WCVP status: keep it, record its code in meta
                    code = status_codes[status] = 100 + sum(v >= 100 for v in status_codes.values())
                batch.append((int(pid), name, rank_code, code, family, genus,
                              _int_or_none(acc), _int_or_none(parent), 1 if homotypic == "T" else 0,
                              n_rows - 1))
                n_kept += 1
                rank_counts[rank] += 1
                status_counts[status] = status_counts.get(status, 0) + 1
                families.add(family)
                if len(batch) >= 50_000:
                    con.executemany("INSERT INTO taxon VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
                    batch.clear()
                    if progress:
                        progress(raw.tell(), total)
            if batch:
                con.executemany("INSERT INTO taxon VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
        if progress:
            progress(total, total)
        con.execute("CREATE INDEX idx_taxon_name ON taxon(name)")
        stats = {
            "schema": SCHEMA_VERSION,
            "rank_codes": RANK_CODES,
            "status_codes": status_codes,
            "rows": n_kept,
            "csv_rows": n_rows,
            "families": len(families - {""}),
            "rank_counts": rank_counts,
            "status_counts": dict(sorted(status_counts.items(), key=lambda kv: -kv[1])),
            "source_file": names_csv.name,
            "source_size": total,
            "source_sha256": _sha256(names_csv),
            "built": _dt.datetime.now().replace(microsecond=0).isoformat(),
            **_readme_meta(names_csv),
        }
        con.executemany("INSERT INTO meta VALUES (?, ?)",
                        [(k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                         for k, v in stats.items()])
        con.commit()
        con.execute("ANALYZE")
        con.commit()
        con.execute("VACUUM")
        con.execute("PRAGMA journal_mode=DELETE")
    except BaseException:
        con.close()
        tmp.unlink(missing_ok=True)
        raise
    con.close()
    os.replace(tmp, out)
    stats["size_bytes"] = out.stat().st_size
    stats["elapsed_s"] = round(time.monotonic() - t0, 1)
    return stats
