"""Checklists (SPEC 4.9 / 5.2 / 6.4 / 7.6): species lists the identification is restricted to.

Import accepts txt (one name per line, ``#`` comments), csv / tsv and xlsx. A line may hold a
scientific name, a scientific name plus a Chinese name, or only a Chinese name; Chinese-only lines
are resolved through the reference library's folder names (and the names given elsewhere in the
same file). Every name is checked against WCVP (GBIF as fallback) through the NameResolver;
synonyms of a species already listed are merged.

Files: <data>/checklists/<id>/checklist.json + source.<ext> (the uploaded file, unchanged).
"""
from __future__ import annotations

import csv
import io
import logging
import math
import os
import re
import shutil
import threading
from pathlib import Path

from .errors import BadInput, NoKey, NotFound, PbiError, Upstream
from .fsutil import now_iso, read_json, short_id, write_json
from .names.parse import CJK, parse_name
from .names.zh import clean_cn

log = logging.getLogger(__name__)

SCHEMA = 1
MAX_BYTES = 20 * 1024 * 1024
MAX_NAME = 80
MAX_REPORT_ITEMS = 500
CID_RE = re.compile(r"^[\w\-.()一-鿿]{1,60}$")
TEXT_EXTS = (".txt", ".csv", ".tsv", ".tab")
XLSX_EXTS = (".xlsx", ".xlsm")
TAXONCLEAN_BATCH = 200
MAX_GPS_PHOTOS = 500          # photo_center reads at most this many photos (evenly spaced)

# Header names (compared lower-case without spaces / underscores / hyphens), best first.
SCI_HEADERS = ("学名", "拉丁名", "拉丁学名", "scientificname", "scientific", "acceptedname", "latinname",
               "latin", "species", "speciesname", "taxonname", "taxon", "name", "种名")
CN_HEADERS = ("中文名", "中文", "中文学名", "中文名称", "中名", "俗名", "cn", "chinese", "chinesename", "zh",
              "common", "commonname", "vernacularname")
_HEADER_STRIP = re.compile(r"[\s_\-]+")
_ZW = re.compile(r"[\s​‌‍﻿　]+")
_LATIN_WORDS = re.compile(r"^\s*([A-Za-z]+)\s+(?:[x×]\s*)?([A-Za-z][A-Za-z\-]+)\b")


class _NullJob:
    def stage(self, *a, **k): pass
    def progress(self, *a, **k): pass
    def warn(self, msg): log.warning(msg)
    def check(self): pass


# -- reading files ------------------------------------------------------------------------------------
def decode_text(data: bytes) -> tuple[str, str]:
    """(text, encoding): UTF-8 (with or without BOM) first, then GBK / GB18030; UTF-16 by BOM."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", "replace"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace"), "utf-16"
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    log.warning("checklist is neither UTF-8 nor GB18030; undecodable bytes replaced")
    return data.decode("utf-8", "replace"), "utf-8"


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return " ".join(str(v).split())


def _xlsx_rows(data: bytes) -> list[list[str]]:
    try:
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise BadInput("无法读取这个 Excel 文件（只支持 .xlsx）", detail=f"{type(exc).__name__}: {exc}") from None
    try:
        sheets = [wb.active] + [ws for ws in wb.worksheets if ws is not wb.active]
        for ws in sheets:
            if ws is None:
                continue
            rows = [[_cell(v) for v in row] for row in ws.iter_rows(values_only=True)]
            while rows and not any(rows[-1]):
                rows.pop()
            if rows:
                return rows
        return []
    finally:
        wb.close()


def _sniff_delimiter(lines: list[str]) -> str | None:
    sample = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")][:50]
    if not sample:
        return None
    best, best_n = None, 0
    for d in ("\t", ",", ";", "，", "|"):
        n = sum(d in ln for ln in sample)
        if n > best_n:
            best, best_n = d, n
    return best if best_n >= max(1, len(sample) // 2) else None


def _read(data: bytes, filename: str) -> tuple[list[list[str]], str, str]:
    """(rows, encoding, kind); kind is "xlsx", "table" or "lines" (one free-form cell per line)."""
    ext = os.path.splitext(filename or "")[1].lower()
    if data.startswith(b"\xd0\xcf\x11\xe0") or ext == ".xls":
        raise BadInput("不支持旧版 .xls 文件，请在 Excel 里另存为 .xlsx 或 .csv")
    if ext in XLSX_EXTS or data.startswith(b"PK\x03\x04"):
        return _xlsx_rows(data), "xlsx", "xlsx"
    text, enc = decode_text(data)
    lines = text.splitlines()
    if ext in (".tsv", ".tab"):
        delim = "\t"
    elif ext == ".csv":
        delim = _sniff_delimiter(lines) or ","
    else:   # .txt and anything else: tab-separated if most lines have tabs, else one name per line
        delim = "\t" if _sniff_delimiter(lines) == "\t" else None
    if delim is None:
        return [[_cell(ln)] if ln.strip() else [] for ln in lines], enc, "lines"
    rows = [[_cell(c) for c in row] for row in csv.reader(lines, delimiter=delim)]
    return rows, enc, "table"


def read_rows(data: bytes, filename: str) -> list[list[str]]:
    """Rows of a txt / csv / tsv / xlsx checklist (row i = line i + 1; blank lines kept as [])."""
    return _read(data, filename)[0]


# -- interpreting rows --------------------------------------------------------------------------------
def has_cjk(text: str) -> bool:
    return bool(text) and CJK.search(text) is not None


def _norm_header(cell: str) -> str:
    return _HEADER_STRIP.sub("", cell.strip().lower())


def _parse_sci(text: str) -> dict | None:
    """parse_name, plus a case-fixed retry for lines like "FICUS HIRTA" / "ficus hirta"."""
    p = parse_name(text)
    if p or not text:
        return p
    m = _LATIN_WORDS.match(text)
    if not m:
        return None
    fixed = f"{m.group(1).capitalize()} {m.group(2).lower()}" + text[m.end():]
    return parse_name(fixed)


def _cn_only(text: str) -> str:
    """The Chinese part of a line without a scientific name ("" when it has none)."""
    return "".join(CJK.findall(text)) if has_cjk(text) else ""


# "山乌桕（红心乌桕）": another name, or a note, behind the name
_ALIAS = re.compile(r"[(（\[【〔][^()（）\[\]【】〔〕]*[一-鿿][^()（）\[\]【】〔〕]*[)）\]】〕]")


def _without_alias(text: str) -> str:
    bare = _ALIAS.sub(" ", text)
    return bare if has_cjk(bare) else text


def _line_cn(raw: str, p: dict | None) -> str:
    """The Chinese name in a text that may hold the scientific name ``p`` too."""
    bare = _without_alias(raw)
    if p is None:
        return _cn_only(bare)
    q = _parse_sci(bare)
    return (q if q and q["species"] == p["species"] and q["cn_name"] else p)["cn_name"]


def _columns(rows: list[list[str]]) -> tuple[int | None, int | None, int | None]:
    """(header_row_index, sci_col, cn_col) for a table; header detection first, then contents."""
    data_rows = [(i, r) for i, r in enumerate(rows) if any(r) and not r[0].lstrip().startswith("#")]
    if not data_rows:
        return None, None, None
    width = max(len(r) for _, r in data_rows)
    hi, head = data_rows[0]
    norm = [_norm_header(c) for c in head]
    sci_col = cn_col = None
    sci_rank = cn_rank = 99
    for j, h in enumerate(norm):
        if h in SCI_HEADERS:
            if SCI_HEADERS.index(h) < sci_rank:
                sci_col, sci_rank = j, SCI_HEADERS.index(h)
        elif h in CN_HEADERS or h.startswith("中文"):
            rank = CN_HEADERS.index(h) if h in CN_HEADERS else 50
            if rank < cn_rank:
                cn_col, cn_rank = j, rank
    body = [r for i, r in data_rows if i != hi] if (sci_col is not None or cn_col is not None) else [r for _, r in data_rows]
    header = hi if (sci_col is not None or cn_col is not None) else None

    def col(j: int) -> list[str]:
        return [r[j] for r in body if j < len(r) and r[j]]

    def parse_share(j: int) -> float:
        cells = col(j)
        return sum(_parse_sci(c) is not None for c in cells) / len(cells) if cells else 0.0

    if sci_col is not None and parse_share(sci_col) < 0.3:
        sci_col = None          # e.g. a "species" column holding epithets only
    if sci_col is None:
        shares = [parse_share(j) for j in range(width)]
        good = [j for j, s in enumerate(shares) if s >= 0.5]
        if good:
            sci_col = good[0]
        elif shares and max(shares) > 0:
            sci_col = shares.index(max(shares))
    if cn_col is None:
        for j in range(width):
            cells = col(j)
            if j != sci_col and cells and sum(has_cjk(c) and _parse_sci(c) is None for c in cells) >= len(cells) / 2:
                cn_col = j
                break
    return header, sci_col, cn_col


def _row_names(row: list[str], kind: str, sci_col, cn_col) -> tuple[str, str, dict | None]:
    """(raw text, Chinese name, parsed scientific name or None) for one data row."""
    if kind == "lines" or (sci_col is None and cn_col is None):
        raw = " ".join(c for c in row if c)
        p = _parse_sci(raw)
        return raw, _line_cn(raw, p), p
    sci_text = row[sci_col] if sci_col is not None and sci_col < len(row) else ""
    cn_text = row[cn_col] if cn_col is not None and cn_col < len(row) else ""
    raw = " ".join(c for c in (sci_text, cn_text) if c) or " ".join(c for c in row if c)
    p = _parse_sci(sci_text) if sci_text else None
    cn = _cn_only(clean_cn(cn_text, simplify=False))        # the first of several names
    return raw, cn or _line_cn(sci_text, p), p


def check_point(lat, lng, radius_km, min_count=1) -> tuple[float, float, float, int]:
    """Validated (lat, lng, radius_km, min_count) for the iNaturalist checklist generator."""
    try:
        lat, lng, radius_km, min_count = float(lat), float(lng), float(radius_km), int(min_count)
    except (TypeError, ValueError):
        raise BadInput("纬度、经度、半径必须是数字") from None
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise BadInput("纬度应在 -90～90，经度应在 -180～180")
    if not 0 < radius_km <= 200:
        raise BadInput("半径应在 0～200 km 之间")
    if min_count < 1:
        raise BadInput("最少观察次数至少为 1")
    return lat, lng, radius_km, min_count


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in km."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def photo_center(folder, max_photos: int = MAX_GPS_PHOTOS) -> dict:
    """Where the photos of a folder were taken (only that folder, like a batch), for the
    iNaturalist generator: median latitude / longitude of the EXIF GPS positions, how far 90 % of
    them lie from it, and a radius to start with. OneDrive files that are only in the cloud are
    skipped (reading them would download them); large folders are sampled evenly."""
    from . import imaging
    from .paths import is_cloud_only, long_path
    folder = str(folder or "").strip().strip('"').strip("'").strip()
    if not folder:
        raise BadInput("请选择照片文件夹")
    folder = os.path.normpath(os.path.abspath(folder))
    if not os.path.isdir(long_path(folder)):
        raise BadInput(f"文件夹不存在：{folder}")
    imaging.register_heif()
    photos = imaging.list_photos(folder)
    if not photos:
        raise BadInput("这个文件夹里没有照片（不含子文件夹）")
    local = [p for p in photos if not is_cloud_only(p)]
    cloud = len(photos) - len(local)
    if len(local) > max_photos > 1:
        step = (len(local) - 1) / (max_photos - 1)
        local = [local[round(i * step)] for i in range(max_photos)]
    pts = [g for g in map(imaging.exif_gps, local) if g]
    if not pts:
        skipped = f"（另有 {cloud} 张只在 OneDrive 云端，没有读取）" if cloud else ""
        raise BadInput(f"读了 {len(local)} 张照片，都没有 GPS 位置{skipped}；请手动填写坐标")
    lats, lngs = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
    center = (lats[len(lats) // 2], lngs[len(lngs) // 2])
    dist = sorted(_km(center, p) for p in pts)
    p90 = dist[max(0, math.ceil(0.9 * len(dist)) - 1)]       # 90 % of the photos are this close
    radius = min(200, max(20, 5 * math.ceil((p90 + 5) / 5)))
    return {"lat": round(center[0], 4), "lng": round(center[1], 4), "photos": len(photos), "read": len(local),
            "with_gps": len(pts), "cloud_only": cloud, "spread_km": round(p90, 1), "max_km": round(dist[-1], 1),
            "radius_km": radius}


# -- store ----------------------------------------------------------------------------------------------
class ChecklistStore:
    def __init__(self, root: Path, resolver, library, config):
        self.root = Path(root)
        self.resolver = resolver
        self.library = library
        self.config = config
        self._lock = threading.RLock()

    # -- paths / files ------------------------------------------------------------------------------
    def _dir(self, cid: str) -> Path:
        if not isinstance(cid, str) or not CID_RE.match(cid) or cid in (".", ".."):
            raise NotFound("找不到该名录")
        d = (self.root / cid).resolve()
        if d.parent != self.root.resolve():
            raise NotFound("找不到该名录")
        return d

    def _read(self, cid: str) -> dict:
        data = read_json(self._dir(cid) / "checklist.json", None)
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise NotFound("找不到该名录")
        return data

    def _default_id(self) -> str | None:
        try:
            return self.config.get("default_checklist") if self.config is not None else None
        except Exception:
            return None

    def _item(self, data: dict) -> dict:
        stats = data.get("stats") or {}
        return {"id": data.get("id"), "name": data.get("name"), "species": stats.get("species", 0),
                "created": data.get("created"), "is_default": data.get("id") == self._default_id(),
                "source_file": data.get("source_file"), "stats": stats,
                "taxonclean": bool(data.get("taxonclean"))}

    # -- name helpers (tolerant of missing components) ---------------------------------------------
    def _accepted(self, sci: str) -> dict:
        try:
            if self.resolver:
                return self.resolver.accepted(sci)
        except Exception:
            log.exception("accepted() failed for %r", sci)
        return {"name": sci, "family": "", "genus": sci.split()[0], "source": ""}

    def _key(self, sci: str) -> str:
        try:
            if self.resolver:
                return self.resolver.canonical_key(sci)
        except Exception:
            log.exception("canonical_key() failed for %r", sci)
        return "n:" + sci

    def _library_cn_map(self) -> dict[str, str]:
        try:
            return dict(self.library.cn_to_sci()) if self.library else {}
        except Exception:
            log.exception("library cn_to_sci failed")
            return {}

    # -- import (SPEC 6.4) --------------------------------------------------------------------------------
    def parse(self, data: bytes, filename: str) -> tuple[list[dict], dict, str]:
        """(entries, stats, encoding) without saving anything."""
        rows, enc, kind = _read(data, filename)
        header, sci_col, cn_col = (None, None, None) if kind == "lines" else _columns(rows)

        lines: list[tuple[int, str, str, dict | None]] = []      # (line, raw, cn, parsed)
        for i, row in enumerate(rows):
            if i == header or not any(row):
                continue
            first = next(c for c in row if c)
            if first.lstrip().startswith("#"):
                continue
            raw, cn, p = _row_names(row, kind, sci_col, cn_col)
            if raw:
                lines.append((i + 1, raw, cn, p))

        # Chinese-only lines: names given elsewhere in this file first, then the library folders
        own_cn: dict[str, str] = {}
        for _ln, _raw, cn, p in lines:
            if p and cn:
                own_cn.setdefault(_ZW.sub("", cn), p["species"])
        lib_cn = None

        names: list[str] = []
        pre: list[dict] = []
        for ln, raw, cn, p in lines:
            e = {"line": ln, "raw": raw, "sci": "", "cn": cn, "accepted": "", "family": "",
                 "status": "unresolved", "resolved_by": ""}
            if p:
                e["sci"] = p["species"]
                if p["infra"]:
                    e["infra"] = p["infra"]
            elif cn:
                key = _ZW.sub("", cn)
                if key in own_cn:
                    e.update(sci=own_cn[key], status="cn_only", resolved_by="checklist")
                else:
                    if lib_cn is None:
                        lib_cn = {_ZW.sub("", k): v for k, v in self._library_cn_map().items()}
                    if key in lib_cn:
                        e.update(sci=lib_cn[key], status="cn_only", resolved_by="library")
            if e["sci"]:
                names.append(e["sci"])
            pre.append(e)

        uniq = list(dict.fromkeys(names))
        if uniq and self.resolver:
            try:
                self.resolver.prefetch(uniq, unknown_only=True)
            except Exception:
                log.exception("prefetch failed")
        acc_of = {n: self._accepted(n) for n in uniq}
        key_of = {n: self._key(n) for n in uniq}

        first_line: dict[str, int] = {}
        stats = {"lines": len(pre), "species": 0, "synonyms": 0, "unresolved": 0, "duplicates": 0, "cn_only": 0}
        for e in pre:
            sci = e["sci"]
            if not sci:
                stats["unresolved"] += 1
                continue
            acc = acc_of[sci]
            src = acc.get("source") or ""
            acc_name = acc.get("name") or ""
            if src:
                e["accepted"], e["family"] = acc_name, acc.get("family") or ""
            if e["status"] == "cn_only":      # resolved_by stays "library" / "checklist"
                stats["cn_only"] += 1
            else:
                e["resolved_by"] = src
                if src and acc_name and acc_name != sci:
                    e["status"] = "synonym"
                elif src == "WCVP":
                    e["status"] = "accepted"
                else:
                    e["status"] = "not_in_wcvp"
            key = key_of[sci]
            e["key"] = key
            if key in first_line:
                e["dup_of"] = first_line[key]
                stats["duplicates"] += 1
            else:
                first_line[key] = e["line"]
                if e["status"] == "synonym":
                    stats["synonyms"] += 1
        stats["species"] = len(first_line)
        return pre, stats, enc

    def import_bytes(self, data: bytes, filename: str, name: str | None = None) -> dict:
        """Parse, resolve and save a checklist; returns the import report (SPEC 7.6)."""
        if not data:
            raise BadInput("名录文件是空的")
        if len(data) > MAX_BYTES:
            raise BadInput(f"名录文件过大（上限 {MAX_BYTES // 1024 // 1024} MB）")
        filename = os.path.basename(filename or "") or "checklist.txt"
        entries, stats, enc = self.parse(data, filename)
        if not stats["species"]:
            sample = "；".join(e["raw"] for e in entries[:5])
            raise BadInput("文件里没有读到可识别的学名（每行写“学名”或“学名 中文名”；只写中文名时须是图库里出现过的名字）",
                           detail=sample[:300])
        stem = os.path.splitext(filename)[0]
        name = " ".join(str(name or stem).split())[:MAX_NAME] or "名录"
        ext = os.path.splitext(filename)[1].lower()
        ext = ext if ext in TEXT_EXTS + XLSX_EXTS else ".txt"
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            for _ in range(20):
                cid = short_id(stem or "checklist")
                if CID_RE.match(cid) and not (self.root / cid).exists():
                    break
            else:  # pragma: no cover - 65536 ids per stem
                raise PbiError("无法生成名录 id")
            d = self.root / cid
            d.mkdir(parents=True)
            try:
                (d / f"source{ext}").write_bytes(data)
                doc = {"schema": SCHEMA, "id": cid, "name": name, "created": now_iso(),
                       "source_file": f"source{ext}", "original_name": filename, "encoding": enc,
                       "entries": entries, "stats": stats}
                write_json(d / "checklist.json", doc)
            except Exception:
                shutil.rmtree(d, ignore_errors=True)
                raise
        log.info("checklist %s imported from %s: %s", cid, filename, stats)
        return self.report(doc)

    def report(self, doc: dict) -> dict:
        """Import report (SPEC 7.6) of a saved checklist document."""
        entries = doc.get("entries") or []
        stats = doc.get("stats") or {}
        synonyms = [{"input": e["sci"], "accepted": e["accepted"], "line": e["line"], "source": e.get("resolved_by", "")}
                    for e in entries if e.get("status") == "synonym"]
        unresolved = [{"line": e["line"], "text": e["raw"]} for e in entries if e.get("status") == "unresolved"]
        dups = [{"line": e["line"], "text": e["raw"], "dup_of": e["dup_of"]} for e in entries if e.get("dup_of")]
        return {"id": doc["id"], "name": doc.get("name"), "source_file": doc.get("source_file"),
                "encoding": doc.get("encoding"), "created": doc.get("created"),
                "is_default": doc["id"] == self._default_id(),
                "lines": stats.get("lines", 0), "species": stats.get("species", 0),
                "synonyms": synonyms[:MAX_REPORT_ITEMS], "unresolved": unresolved[:MAX_REPORT_ITEMS],
                "cn_only_resolved": stats.get("cn_only", 0), "duplicates": stats.get("duplicates", 0),
                "duplicate_entries": dups[:MAX_REPORT_ITEMS],
                "not_in_wcvp": [e["sci"] for e in entries if e.get("status") == "not_in_wcvp"
                                and not e.get("dup_of")][:MAX_REPORT_ITEMS],
                "stats": stats}

    def species_keys(self, cid) -> set[str]:
        """The species of a checklist: their canonical keys and the names as written."""
        entries = [e for e in self._read(cid)["entries"] if e.get("sci") and e.get("status") != "unresolved"]
        return {k for e in entries for k in (e.get("key"), "n:" + e["sci"]) if k}

    def cn_names(self) -> dict[str, str]:
        """{scientific name: Chinese name} over every imported checklist (the default one wins)."""
        out: dict[str, str] = {}
        for it in sorted(self.list(), key=lambda x: bool(x.get("is_default"))):
            try:
                out.update({sci: cn for sci, cn in self.load(it["id"])[1].items() if cn and sci})
            except Exception:
                log.exception("cannot read checklist %s", it.get("id"))
        return out

    def cn_pairs(self) -> dict[str, str]:
        """{Chinese name: scientific name} over every imported checklist (the default one wins a
        clash) - lets the reference library read folders named only in Chinese."""
        out: dict[str, str] = {}
        items = self.list()
        items.sort(key=lambda x: bool(x.get("is_default")))     # default last = wins
        for it in items:
            try:
                _names, cn_of = self.load(it["id"])
            except Exception:
                log.exception("cannot read checklist %s", it.get("id"))
                continue
            for sci, cn in cn_of.items():
                if cn and sci:
                    out[cn] = sci
        return out

    # -- CRUD -----------------------------------------------------------------------------------------
    def list(self) -> list[dict]:
        out = []
        if not self.root.is_dir():
            return out
        for d in self.root.iterdir():
            if not d.is_dir() or not CID_RE.match(d.name):
                continue
            data = read_json(d / "checklist.json", None)
            if isinstance(data, dict) and data.get("id") == d.name:
                out.append(self._item(data))
        out.sort(key=lambda x: (x.get("created") or "", x["id"]), reverse=True)
        return out

    def get(self, cid) -> dict:
        data = self._read(cid)
        data["is_default"] = data.get("id") == self._default_id()
        return data

    def load(self, cid) -> tuple[list[str], dict[str, str]]:
        """(sorted unique scientific names, {sci: Chinese name}) - the legacy read_checklist
        contract. Synonyms of a species listed earlier are merged into the first name given."""
        data = self._read(cid)
        keep: dict[str, str] = {}      # key -> first sci
        cn_by_key: dict[str, str] = {}
        for e in data["entries"]:
            sci = e.get("sci")
            if not sci or e.get("status") == "unresolved":
                continue
            key = e.get("key") or "n:" + sci
            keep.setdefault(key, sci)
            if e.get("cn") and key not in cn_by_key:
                cn_by_key[key] = e["cn"]
        names = sorted(set(keep.values()))
        cn_of = {keep[k]: cn for k, cn in cn_by_key.items() if k in keep}
        return names, cn_of

    def update(self, cid, name: str | None = None, default: bool | None = None) -> dict:
        with self._lock:
            data = self._read(cid)
            if name is not None:
                name = " ".join(str(name).split())[:MAX_NAME]
                if not name:
                    raise BadInput("名录名称不能为空")
                data["name"] = name
                write_json(self._dir(cid) / "checklist.json", data)
            if default is not None and self.config is not None:
                if default:
                    self.config.update({"default_checklist": cid})
                elif self._default_id() == cid:
                    self.config.update({"default_checklist": None})
        return self._item(data)

    def delete(self, cid) -> None:
        with self._lock:
            d = self._dir(cid)
            if not (d / "checklist.json").is_file():
                raise NotFound("找不到该名录")
            shutil.rmtree(d)
            if self.config is not None and self._default_id() == cid:
                self.config.update({"default_checklist": None})
        log.info("checklist %s deleted", cid)

    # -- TaxonClean check (P1) ----------------------------------------------------------------------
    def taxonclean(self, cid, botai, job) -> dict:
        """Check every name with Bot.TaxonClean: fill missing Chinese names, resolve names neither
        WCVP nor GBIF knew, and list names whose accepted name differs from WCVP's."""
        job = job or _NullJob()
        if not botai:
            raise PbiError("BotAI 组件不可用", status=503)
        if not botai.configured():
            raise NoKey("还没有设置 BotAI key（在设置页填写后再校对）")
        data = self._read(cid)
        names = list(dict.fromkeys(e["sci"] for e in data["entries"] if e.get("sci")))
        job.stage("taxonclean", "TaxonClean 校对", total=len(names))
        recs: dict[str, dict] = {}
        for start in range(0, len(names), TAXONCLEAN_BATCH):
            job.check()
            chunk = names[start:start + TAXONCLEAN_BATCH]
            recs.update(botai.taxon_match(chunk) or {})
            job.progress(done=min(start + len(chunk), len(names)))

        from .names.resolver import taxonclean_cn

        cn_filled = acc_filled = 0
        disagree: list[dict] = []
        for e in data["entries"]:
            rec = recs.get(e.get("sci") or "")
            if not isinstance(rec, dict):
                continue
            tc_acc = str(rec.get("accepted_name") or "").strip()
            cn = taxonclean_cn(rec)
            e["taxonclean"] = {"accepted": tc_acc, "status": rec.get("taxonomicStatus") or "",
                               "cn": cn, "family": rec.get("family") or "", "family_zh": rec.get("family_zh") or ""}
            if e.get("dup_of"):                  # merged into an earlier line; that one is what counts
                continue
            if cn and not e.get("cn"):
                e["cn"], e["cn_source"] = cn, "taxonclean"
                cn_filled += 1
            if tc_acc and not e.get("resolved_by"):
                e["accepted"], e["family"], e["resolved_by"] = tc_acc, rec.get("family") or "", "TaxonClean"
                acc_filled += 1
            elif tc_acc and e.get("accepted") and e.get("resolved_by") in ("WCVP", "GBIF"):
                tp, wp = parse_name(tc_acc), parse_name(e["accepted"])
                if tp and wp and tp["species"] != wp["species"]:
                    disagree.append({"line": e["line"], "sci": e["sci"], "accepted": e["accepted"],
                                     "source": e["resolved_by"], "taxonclean": tc_acc})
        summary = {"checked": now_iso(), "names": len(names), "matched": len(recs), "cn_filled": cn_filled,
                   "accepted_filled": acc_filled, "disagree": disagree[:MAX_REPORT_ITEMS]}
        with self._lock:
            current = self._read(cid)           # renamed meanwhile? keep the new name
            data["name"] = current.get("name", data.get("name"))
            data["taxonclean"] = summary
            write_json(self._dir(cid) / "checklist.json", data)
        log.info("checklist %s TaxonClean: %d/%d matched, %d Chinese names filled", cid, len(recs), len(names), cn_filled)
        return {"id": cid, **summary}

    # -- GBIF ahead of the first identification --------------------------------------------------------
    def gbif_missing(self, cid) -> int:
        """How many of the checklist's names GBIF has not answered yet (0 when GBIF is off)."""
        names, _cn = self.load(cid)
        if not self.resolver or not hasattr(self.resolver, "gbif_todo"):
            return 0
        return len(self.resolver.gbif_todo(names))

    def prefetch(self, cid, job=None) -> dict:
        """Ask GBIF about every name of the checklist now, with progress. A batch needs the GBIF
        species key of each checklist name (to match synonyms across sources); without this the
        first identification with a large checklist waits for thousands of requests."""
        job = job or _NullJob()
        names, _cn = self.load(cid)
        stats = {"names": len(names), "queried": 0, "failed": 0}
        if self.resolver and hasattr(self.resolver, "gbif_todo"):
            stats = self.resolver.prefetch(names, job=job, stage=("gbif", "查询 GBIF 异名关系"))
        if stats.get("failed"):
            job.warn(f"GBIF 暂时连不上，{stats['failed']} 个名字没查到；开始识别时会再查")
        log.info("checklist %s GBIF prefetch: %s", cid, stats)
        return {"id": cid, **stats}

    # -- extra: checklist from iNaturalist observations -------------------------------------------------
    def import_inat(self, inat, lat: float, lng: float, radius_km: float, name: str | None = None,
                    job=None, min_count: int = 1) -> dict:
        """Checklist of the research-grade vascular plants iNaturalist users observed within
        ``radius_km`` of (lat, lng) (like the legacy lists/inat_dapeng_20km.txt)."""
        job = job or _NullJob()
        lat, lng, radius_km, min_count = check_point(lat, lng, radius_km, min_count)
        if not inat:
            raise PbiError("iNaturalist 组件不可用", status=503)
        job.stage("inat", "查询 iNaturalist 观察记录")
        try:
            rows = inat.species_counts(lat, lng, radius_km, job=job)
        except PbiError:
            raise
        except Exception as exc:
            raise Upstream("无法连接 iNaturalist（检查网络或代理）", code="NETWORK",
                           detail=f"{type(exc).__name__}: {exc}"[:300]) from None
        rows = [r for r in rows if int(r.get("count") or 0) >= min_count]
        if not rows:
            raise BadInput("这个范围内 iNaturalist 上没有研究级的维管植物记录")
        ns = f"{abs(lat):.2f}{'N' if lat >= 0 else 'S'}"
        ew = f"{abs(lng):.2f}{'E' if lng >= 0 else 'W'}"
        head = (f"# iNaturalist research-grade vascular plants within {radius_km:g} km of {ns} {ew}"
                f" ({len(rows)} taxa, {now_iso()})")
        simplify = self.config is None or bool(self.config.get("names.simplify_cn", True))
        lines = [head] + [f"{r['sci']} {clean_cn(r.get('cn'), simplify=simplify)}".strip() for r in rows]
        filename = f"inat_{ns}_{ew}_{radius_km:g}km.txt"
        job.stage("import", "导入名录")
        return self.import_bytes(("\n".join(lines) + "\n").encode("utf-8"), filename,
                                 name or f"iNaturalist {ns} {ew} {radius_km:g} km")
