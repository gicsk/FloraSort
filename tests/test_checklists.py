"""checklists: import (txt / GBK csv / xlsx), Chinese-only lines, comments, duplicates, synonym
merging, the store's CRUD, TaxonClean check, the iNaturalist generator and the HTTP API."""
from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.parse import quote

import pytest
import requests

from florasort.cache import KvCache
from florasort.checklists import ChecklistStore, decode_text, photo_center, read_rows
from florasort.config import Config
from florasort.errors import BadInput, NoKey, NotFound
from florasort.names.gbif import FIELDS, Gbif
from florasort.names.inat import INat
from florasort.names.resolver import NameResolver
from florasort.names.wcvp import Wcvp, build_db

NAMES_CSV = """plant_name_id|taxon_rank|taxon_status|family|genus|taxon_name|accepted_plant_name_id|parent_plant_name_id|homotypic_synonym
1|Species|Accepted|Moraceae|Ficus|Ficus hirta|1||
2|Species|Accepted|Fabaceae|Wisteriopsis|Wisteriopsis reticulata|2||
3|Species|Synonym|Fabaceae|Callerya|Callerya reticulata|2||T
4|Species|Accepted|Orchidaceae|Cymbidium|Cymbidium ensifolium|4||
5|Species|Accepted|Araliaceae|Heptapleurum|Heptapleurum heptaphyllum|5||
6|Species|Synonym|Araliaceae|Schefflera|Schefflera heptaphylla|5||T
7|Species|Accepted|Myrtaceae|Rhodomyrtus|Rhodomyrtus tomentosa|7||
"""

TXT = """# 测试名录（注释行）
Ficus hirta 粗叶榕
Callerya reticulata 网络鸡血藤
Wisteriopsis reticulata
建兰
Ficus hirta

粗叶榕
Rhodomyrtus tomentosa 桃金娘
Plantus imaginarius 假想植物
Ficus sp. 榕属一种
不存在的植物
FICUS HIRTA
"""


class FakeLibrary:
    def __bool__(self):
        return True

    def cn_to_sci(self):
        return {"建兰": "Cymbidium ensifolium", "鹅掌柴": "Schefflera heptaphylla"}


class FakeBotAI:
    def __init__(self, records, configured=True):
        self.records, self._configured, self.calls = records, configured, []

    def configured(self):
        return self._configured

    def taxon_match(self, names, batch=200):
        self.calls.append(list(names))
        return {n: self.records[n] for n in names if n in self.records}


class FakeJob:
    def __init__(self):
        self.stages, self.warnings = [], []

    def stage(self, key, label, total=None):
        self.stages.append(key)

    def progress(self, *a, **k):
        pass

    def warn(self, msg):
        self.warnings.append(msg)

    def check(self):
        pass


@pytest.fixture
def env(tmp_path):
    src = tmp_path / "wcvp_names.csv"
    src.write_text(NAMES_CSV, encoding="utf-8")
    build_db(src, tmp_path / "wcvp.sqlite")
    wcvp = Wcvp(tmp_path / "wcvp.sqlite")
    kv = KvCache(tmp_path / "cache.sqlite")
    def no_net():
        raise AssertionError("no network in this test")
    resolver = NameResolver(wcvp, Gbif(kv, no_net, online=False), INat(kv, no_net, enabled=False), kv, {})
    config = Config(tmp_path / "config.json")
    store = ChecklistStore(tmp_path / "checklists", resolver, FakeLibrary(), config)
    yield store
    kv.close()
    wcvp.close()


def by_line(report_or_doc, store=None):
    doc = store.get(report_or_doc["id"]) if store else report_or_doc
    return {e["line"]: e for e in doc["entries"]}


def test_utf8_txt(env):
    rep = env.import_bytes(TXT.encode("utf-8"), "云开山.txt")
    assert rep["name"] == "云开山" and rep["encoding"] == "utf-8" and rep["source_file"] == "source.txt"
    assert rep["lines"] == 11 and rep["species"] == 5
    assert rep["duplicates"] == 4 and rep["cn_only_resolved"] == 2
    assert rep["stats"] == {"lines": 11, "species": 5, "synonyms": 1, "unresolved": 2, "duplicates": 4, "cn_only": 2}
    assert rep["synonyms"] == [{"input": "Callerya reticulata", "accepted": "Wisteriopsis reticulata", "line": 3,
                                "source": "WCVP"}]
    assert rep["unresolved"] == [{"line": 11, "text": "Ficus sp. 榕属一种"}, {"line": 12, "text": "不存在的植物"}]
    assert [d["line"] for d in rep["duplicate_entries"]] == [4, 6, 8, 13]
    assert rep["not_in_wcvp"] == ["Plantus imaginarius"]

    e = by_line(rep, env)
    assert 1 not in e                                            # comment
    assert {k: e[2][k] for k in ("raw", "sci", "cn", "accepted", "family", "status", "resolved_by")} == {
        "raw": "Ficus hirta 粗叶榕", "sci": "Ficus hirta", "cn": "粗叶榕", "accepted": "Ficus hirta",
        "family": "Moraceae", "status": "accepted", "resolved_by": "WCVP"}
    assert e[3]["status"] == "synonym" and e[3]["accepted"] == "Wisteriopsis reticulata"
    assert e[4]["dup_of"] == 3                                   # synonym merged with the line above
    assert e[5]["status"] == "cn_only" and e[5]["resolved_by"] == "library" and e[5]["sci"] == "Cymbidium ensifolium"
    assert e[5]["family"] == "Orchidaceae"
    assert e[6]["dup_of"] == 2 and 7 not in e                    # exact repeat; blank line skipped
    assert e[8]["status"] == "cn_only" and e[8]["resolved_by"] == "checklist" and e[8]["dup_of"] == 2
    assert e[10]["status"] == "not_in_wcvp" and e[10]["resolved_by"] == "" and e[10]["accepted"] == ""
    assert e[11]["status"] == "unresolved" and e[12]["status"] == "unresolved" and e[11]["sci"] == ""
    assert e[13]["sci"] == "Ficus hirta" and e[13]["dup_of"] == 2   # upper-case line fixed

    names, cn = env.load(rep["id"])
    assert names == ["Callerya reticulata", "Cymbidium ensifolium", "Ficus hirta", "Plantus imaginarius",
                     "Rhodomyrtus tomentosa"]
    assert cn == {"Ficus hirta": "粗叶榕", "Callerya reticulata": "网络鸡血藤", "Cymbidium ensifolium": "建兰",
                  "Rhodomyrtus tomentosa": "桃金娘", "Plantus imaginarius": "假想植物"}
    saved = Path(env.root, rep["id"], "source.txt").read_bytes()
    assert saved == TXT.encode("utf-8")


def test_gbk_csv_with_header(env):
    text = "学名,中文名,科\nSchefflera heptaphylla,鹅掌柴,五加科\nFicus hirta,粗叶榕,桑科\n,建兰,兰科\n#略过,,\n"
    rep = env.import_bytes(text.encode("gbk"), "名录.csv", name="  广东  名录 ")
    assert rep["encoding"] == "gbk" and rep["name"] == "广东 名录" and rep["source_file"] == "source.csv"
    assert rep["lines"] == 3 and rep["species"] == 3
    e = by_line(rep, env)
    assert e[2]["sci"] == "Schefflera heptaphylla" and e[2]["cn"] == "鹅掌柴"
    assert e[2]["accepted"] == "Heptapleurum heptaphyllum" and e[2]["family"] == "Araliaceae"
    assert e[3]["cn"] == "粗叶榕" and e[3]["status"] == "accepted"
    assert e[4]["status"] == "cn_only" and e[4]["sci"] == "Cymbidium ensifolium"
    assert 1 not in e and 5 not in e
    assert rep["synonyms"][0]["accepted"] == "Heptapleurum heptaphyllum"


def test_one_chinese_name_per_species(env):
    """Another name in brackets or behind a separator is not glued to the first one: folders are named after it."""
    from florasort.checklists import _row_names
    for cell, cn in (("山乌桕（红心乌桕）", "山乌桕"), ("山乌桕、红心乌桕", "山乌桕"), ("（栽培）桂花", "桂花"), ("（桂花）", "桂花"), ("", ""), ("-", ""),
                     ("粗叶 榕", "粗叶榕"), ("馬藍", "馬藍")):          # written in two parts; Traditional stays as the user wrote it
        assert _row_names(["Triadica cochinchinensis", cell], "table", 0, 1)[1] == cn, cell
    for line, cn in (("Triadica cochinchinensis Lour. 山乌桕（红心乌桕）", "山乌桕"), ("粗叶榕（桑科） Ficus hirta (L.) Vahl", "粗叶榕"),
                     ("粗叶榕（Ficus hirta 五指毛桃）", "粗叶榕五指毛桃"), ("Ficus hirta（粗叶榕）", "粗叶榕"), ("山乌桕（红心乌桕）", "山乌桕")):
        assert _row_names([line], "lines", None, None)[1] == cn, line


def test_utf8_bom_csv_semicolon_without_header(env):
    text = "﻿Ficus hirta;粗叶榕\nRhodomyrtus tomentosa;桃金娘\n"
    rep = env.import_bytes(text.encode("utf-8"), "list.csv")
    assert rep["encoding"] == "utf-8-sig" and rep["species"] == 2
    names, cn = env.load(rep["id"])
    assert cn == {"Ficus hirta": "粗叶榕", "Rhodomyrtus tomentosa": "桃金娘"}


def _xlsx(rows) -> bytes:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_xlsx_with_header(env):
    data = _xlsx([["序号", "Scientific name", "Chinese"],
                  [1, "Ficus hirta Vahl", "粗叶榕"],
                  [2, "Callerya reticulata (Benth.) Schot", "网络鸡血藤"],
                  [None, None, None],
                  [4, "Cymbidium ensifolium", None]])
    rep = env.import_bytes(data, "records.xlsx")
    assert rep["encoding"] == "xlsx" and rep["source_file"] == "source.xlsx"
    assert rep["lines"] == 3 and rep["species"] == 3
    e = by_line(rep, env)
    assert sorted(e) == [2, 3, 5]
    assert e[2]["sci"] == "Ficus hirta" and e[2]["cn"] == "粗叶榕"
    assert e[3]["status"] == "synonym" and e[5]["cn"] == ""


def test_xlsx_without_header_and_read_rows(env):
    data = _xlsx([["Ficus hirta", "粗叶榕"], ["Rhodomyrtus tomentosa", "桃金娘"], ["Cymbidium ensifolium", ""]])
    assert read_rows(data, "x.xlsx")[0] == ["Ficus hirta", "粗叶榕"]
    rep = env.import_bytes(data, "x.xlsx")
    names, cn = env.load(rep["id"])
    assert names == ["Cymbidium ensifolium", "Ficus hirta", "Rhodomyrtus tomentosa"]
    assert cn == {"Ficus hirta": "粗叶榕", "Rhodomyrtus tomentosa": "桃金娘"}


def test_tab_separated_txt(env):
    text = "Ficus hirta\t粗叶榕\nCymbidium ensifolium\t建兰\n"
    rows = read_rows(text.encode("utf-8"), "a.txt")
    assert rows == [["Ficus hirta", "粗叶榕"], ["Cymbidium ensifolium", "建兰"]]
    rep = env.import_bytes(text.encode("utf-8"), "a.txt")
    assert env.load(rep["id"])[1] == {"Ficus hirta": "粗叶榕", "Cymbidium ensifolium": "建兰"}


def test_decode_text():
    assert decode_text("粗叶榕".encode("gbk")) == ("粗叶榕", "gbk")
    assert decode_text("﻿粗叶榕".encode("utf-8")) == ("粗叶榕", "utf-8-sig")
    assert decode_text("粗叶榕".encode("utf-16")) == ("粗叶榕", "utf-16")
    assert decode_text("𠀀".encode("gb18030"))[1] in ("gb18030", "gbk")


def test_rejects_bad_files(env):
    with pytest.raises(BadInput):
        env.import_bytes(b"", "a.txt")
    with pytest.raises(BadInput):
        env.import_bytes("不存在的植物\n另一个\n".encode("utf-8"), "a.txt")
    with pytest.raises(BadInput):
        env.import_bytes(b"\xd0\xcf\x11\xe0" + b"\0" * 100, "old.xls")
    with pytest.raises(BadInput):
        env.import_bytes(b"PK\x03\x04garbage", "broken.xlsx")
    with pytest.raises(BadInput):
        env.import_bytes(b"Ficus hirta\n" * (2 * 1024 * 1024), "big.txt")
    assert env.list() == []


def test_store_crud(env):
    a = env.import_bytes(b"Ficus hirta\n", "a.txt")
    b = env.import_bytes(b"Rhodomyrtus tomentosa\n", "b.txt", name="B 名录")
    items = env.list()
    assert {i["id"] for i in items} == {a["id"], b["id"]}
    assert all(set(i) >= {"id", "name", "species", "created", "is_default"} for i in items)
    assert env.get(a["id"])["schema"] == 1 and env.get(a["id"])["is_default"] is False

    item = env.update(a["id"], name="新名字", default=True)
    assert item["name"] == "新名字" and item["is_default"] is True
    assert env.config.get("default_checklist") == a["id"]
    assert [i["is_default"] for i in env.list() if i["id"] == b["id"]] == [False]
    env.update(b["id"], default=False)                        # not the default: no change
    assert env.config.get("default_checklist") == a["id"]
    with pytest.raises(BadInput):
        env.update(a["id"], name="   ")

    env.delete(a["id"])
    assert env.config.get("default_checklist") is None
    assert [i["id"] for i in env.list()] == [b["id"]]
    for bad in (a["id"], "../checklists", "..", "nope", "a/b", ""):
        with pytest.raises(NotFound):
            env.get(bad)
    with pytest.raises(NotFound):
        env.delete(a["id"])


def test_taxonclean(env):
    text = "Wisteriopsis reticulata\nPlantus imaginarius\nCallerya reticulata 网络鸡血藤\nFicus hirta\n"
    rep = env.import_bytes(text.encode("utf-8"), "a.txt")
    with pytest.raises(NoKey):
        env.taxonclean(rep["id"], FakeBotAI({}, configured=False), FakeJob())
    bot = FakeBotAI({
        "Plantus imaginarius": {"accepted_name": "Plantus realis", "family": "Fakeaceae", "common_name": "nan"},
        "Wisteriopsis reticulata": {"accepted_name": "Wisteriopsis reticulata", "common_name": "网络崖豆藤"},
        "Callerya reticulata": {"accepted_name": "Millettia reticulata", "common_name": "网络鸡血藤"},
        "Ficus hirta": {"accepted_name": "Ficus hirtella", "common_name": "粗叶榕", "family_zh": "桑科"},
    })
    env.update(rep["id"], name="改名")
    job = FakeJob()
    out = env.taxonclean(rep["id"], bot, job)
    assert job.stages == ["taxonclean"] and len(bot.calls) == 1
    assert out["matched"] == 4 and out["cn_filled"] == 2 and out["accepted_filled"] == 1
    assert out["disagree"] == [{"line": 4, "sci": "Ficus hirta", "accepted": "Ficus hirta",
                                "source": "WCVP", "taxonclean": "Ficus hirtella"}]   # line 3 is a duplicate
    doc = env.get(rep["id"])
    e = by_line(doc)
    assert e[1]["cn"] == "网络崖豆藤" and e[1]["cn_source"] == "taxonclean"
    assert e[2]["accepted"] == "Plantus realis" and e[2]["resolved_by"] == "TaxonClean"
    assert e[4]["taxonclean"]["family_zh"] == "桑科"
    assert e[3]["taxonclean"]["accepted"] == "Millettia reticulata"
    assert doc["name"] == "改名" and doc["taxonclean"]["names"] == 4
    assert env.list()[0]["taxonclean"] is True
    names, cn = env.load(rep["id"])
    assert names == ["Ficus hirta", "Plantus imaginarius", "Wisteriopsis reticulata"]
    assert cn == {"Wisteriopsis reticulata": "网络崖豆藤", "Ficus hirta": "粗叶榕"}


class FakeINat:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def __bool__(self):
        return True

    def species_counts(self, lat, lng, radius_km, job=None):
        self.calls.append((lat, lng, radius_km))
        return self.rows


def test_import_inat(env):
    inat = FakeINat([{"sci": "Ficus hirta", "cn": "粗叶榕", "count": 9, "rank": "species"},
                     {"sci": "Rhodomyrtus tomentosa", "cn": "", "count": 1, "rank": "species"},
                     {"sci": "Ficus pumila var. awkeotsang", "cn": "", "count": 3, "rank": "variety"}])
    rep = env.import_inat(inat, 22.56, 114.5, 20, job=FakeJob())
    assert inat.calls == [(22.56, 114.5, 20.0)]
    assert rep["name"] == "iNaturalist 22.56N 114.50E 20 km" and rep["species"] == 3
    names, cn = env.load(rep["id"])
    assert "Ficus pumila" in names and cn["Ficus hirta"] == "粗叶榕"
    src = Path(env.root, rep["id"], "source.txt").read_text(encoding="utf-8")
    assert src.startswith("# iNaturalist research-grade vascular plants within 20 km of 22.56N 114.50E")
    rep2 = env.import_inat(inat, -10, -60.5, 5, name="南美", min_count=2)
    assert rep2["name"] == "南美" and rep2["species"] == 2
    with pytest.raises(BadInput):
        env.import_inat(inat, 95, 0, 10)
    with pytest.raises(BadInput):
        env.import_inat(inat, 10, 0, 0)
    with pytest.raises(BadInput):
        env.import_inat(FakeINat([]), 10, 0, 10)


# -- HTTP API ---------------------------------------------------------------------------------------------
def test_api_flow(live_server):
    ctx = live_server.ctx
    ctx.config.update({"names": {"gbif_online": False, "inat_zh": False}})
    if not ctx.checklists:
        pytest.skip(f"checklists unavailable: {ctx.unavailable}")
    body = "Ficus hirta 粗叶榕\nCallerya reticulata\nPlantus imaginarius\n".encode("utf-8")
    headers = {"X-PBI": "1", "Content-Type": "application/octet-stream",
               "X-Filename": quote("云开山 名录.txt"), "X-Name": quote("云开山")}
    status, rep = live_server.json("POST", "/api/checklists", body, headers)
    assert status == 200, rep
    cid = rep["id"]
    assert cid.startswith("云开山_名录-")          # ids keep CJK; URLs must percent-encode them
    url = "/api/checklists/" + quote(cid)
    assert rep["name"] == "云开山" and rep["species"] == 3
    if ctx.wcvp and ctx.wcvp.available:
        syn = {s["input"]: s["accepted"] for s in rep["synonyms"]}
        assert syn["Callerya reticulata"] == "Wisteriopsis reticulata"
        assert syn.get("Ficus hirta", "Ficus simplicissima") == "Ficus simplicissima"   # WCVP v16
        assert rep["not_in_wcvp"] == ["Plantus imaginarius"]

    status, items = live_server.json("GET", "/api/checklists")
    assert status == 200 and [i["id"] for i in items] == [cid]
    status, doc = live_server.json("GET", url)
    assert status == 200 and doc["entries"][0]["sci"] == "Ficus hirta"
    status, item = live_server.json("PATCH", url, {"default": True, "name": "新"},
                                    {"X-PBI": "1"})
    assert status == 200 and item["is_default"] and item["name"] == "新"
    assert ctx.config.get("default_checklist") == cid
    status, err = live_server.json("PATCH", url, {"default": "yes"}, {"X-PBI": "1"})
    assert status == 400 and err["error"]["code"] == "BAD_INPUT"

    status, err = live_server.json("POST", url + "/taxonclean", {}, {"X-PBI": "1"})
    if ctx.botai:
        assert status == 412 and err["error"]["code"] == "NO_KEY"
    status, err = live_server.json("POST", "/api/checklists/nope-0000/taxonclean", {}, {"X-PBI": "1"})
    assert status == 404

    # iNaturalist generator: bad input is rejected before any job (and request) starts
    for bad in ({"lng": 114.5}, {"lat": 95, "lng": 0}, {"lat": 22.5, "lng": 114.5, "radius_km": 0},
                {"lat": "x", "lng": 114.5}):
        status, err = live_server.json("POST", "/api/checklists/inat", bad, {"X-PBI": "1"})
        assert status == 400 and err["error"]["code"] == "BAD_INPUT", (bad, err)

    status, err = live_server.json("POST", "/api/checklists", b"", {"X-PBI": "1", "X-Filename": "a.txt"})
    assert status == 400
    status, err = live_server.json("POST", "/api/checklists", "不存在\n".encode("utf-8"),
                                   {"X-PBI": "1", "X-Filename": "a.txt"})
    assert status == 400 and err["error"]["message"]

    status, _ = live_server.json("DELETE", url, None, {"X-PBI": "1"})
    assert status == 200
    assert live_server.json("GET", url)[0] == 404
    assert ctx.config.get("default_checklist") is None


# -- GBIF prefetch after import ---------------------------------------------------------------------------
def test_prefetch_asks_gbif_once_for_every_name(env):
    from test_names_remote import FakeSession, gbif_answer
    s = FakeSession(gbif_answer)
    env.resolver.gbif = Gbif(env.resolver.kv, lambda: s, online=True)
    rep = env.import_bytes(TXT.encode("utf-8"), "a.txt")
    names, _cn = env.load(rep["id"])
    assert len(names) == 5
    # the import itself only asked about the name WCVP does not know
    assert [c[1]["name"] for c in s.calls] == ["Plantus imaginarius"]
    assert env.gbif_missing(rep["id"]) == 4
    job = FakeJob()
    assert env.prefetch(rep["id"], job) == {"id": rep["id"], "names": 5, "queried": 4, "failed": 0}
    assert job.stages == ["gbif"] and not job.warnings and len(s.calls) == 5
    assert env.gbif_missing(rep["id"]) == 0
    assert env.prefetch(rep["id"])["queried"] == 0 and len(s.calls) == 5     # cached: no request


def test_prefetch_warns_when_gbif_is_down(env):
    from test_names_remote import FakeSession
    down = FakeSession(lambda u, p: requests.ConnectionError("down"))
    env.resolver.gbif = Gbif(env.resolver.kv, lambda: down, online=True)
    rep = env.import_bytes("Rhodomyrtus tomentosa\nFicus hirta\n".encode("utf-8"), "b.txt")
    assert down.calls == []                      # both in WCVP: the import asked nothing
    job = FakeJob()
    out = env.prefetch(rep["id"], job)
    assert out["queried"] == 2 and out["failed"] == 2
    assert len(job.warnings) == 1 and "GBIF" in job.warnings[0]
    assert env.gbif_missing(rep["id"]) == 2      # errors are not cached: asked again next time


# -- photo GPS centre for the iNaturalist generator ---------------------------------------------------------
def test_photo_center(tmp_path, monkeypatch):
    from fakes import make_jpeg
    import florasort.paths as paths_mod
    d = tmp_path / "trip"
    spots = [(22.30, 111.60)] * 6 + [(22.32, 111.62)] * 3 + [(22.80, 112.10)]    # one far-away photo
    for i, gps in enumerate(spots):
        make_jpeg(d / f"IMG_{i:02d}.jpg", gps=gps, noise_seed=i)
    make_jpeg(d / "IMG_90.jpg")                                                  # no GPS
    make_jpeg(d / "sub" / "IMG_99.jpg", gps=(40.0, 116.0))                       # subfolders are not read
    c = photo_center(d)
    assert (c["lat"], c["lng"]) == (22.30, 111.60)                               # median: the outlier is ignored
    assert c["photos"] == 11 and c["read"] == 11 and c["with_gps"] == 10 and c["cloud_only"] == 0
    assert 2 < c["spread_km"] < 4 and c["max_km"] > 70
    assert c["radius_km"] == 20                                                  # at least 20 km
    # large folders are sampled evenly; cloud-only files are never opened
    assert photo_center(d, max_photos=4)["read"] == 4
    opened = []
    import florasort.imaging as imaging_mod
    real = imaging_mod.exif_gps
    monkeypatch.setattr(imaging_mod, "exif_gps", lambda p: opened.append(p) or real(p))
    monkeypatch.setattr(paths_mod, "is_cloud_only", lambda p: p.endswith(("00.jpg", "01.jpg")))
    c = photo_center(d)
    assert c["cloud_only"] == 2 and c["read"] == 9 and not any(p.endswith(("00.jpg", "01.jpg")) for p in opened)
    # spread out photos get a larger radius
    far = tmp_path / "far"
    for i in range(10):
        make_jpeg(far / f"P{i}.jpg", gps=(22.0 + i * 0.05, 111.0), noise_seed=i)
    assert photo_center(far)["radius_km"] >= 30
    with pytest.raises(BadInput, match="GPS"):
        photo_center(_no_gps(tmp_path))
    (tmp_path / "empty").mkdir()
    with pytest.raises(BadInput, match="没有照片"):
        photo_center(tmp_path / "empty")
    with pytest.raises(BadInput):
        photo_center(tmp_path / "nope")
    with pytest.raises(BadInput):
        photo_center("  ")


def _no_gps(root):
    from fakes import make_jpeg
    d = root / "nogps"
    for i in range(3):
        make_jpeg(d / f"N{i}.jpg", noise_seed=i)
    return d


def test_api_prefetch_and_photo_center(live_server, tmp_path, monkeypatch):
    ctx = live_server.ctx
    if not ctx.checklists or not ctx.names:
        pytest.skip(f"checklists unavailable: {ctx.unavailable}")
    asked = []

    def fake_query(self, name):
        asked.append(name)
        return {**{k: None for k in FIELDS}, "matchType": "NONE"}

    monkeypatch.setattr(Gbif, "_query", fake_query)
    ctx.config.update({"names": {"gbif_online": True, "inat_zh": False}})
    headers = {"X-PBI": "1", "Content-Type": "application/octet-stream", "X-Filename": "a.txt"}
    status, rep = live_server.json("POST", "/api/checklists", b"Ficus hirta\nRhodomyrtus tomentosa\n", headers)
    assert status == 200, rep
    url = "/api/checklists/" + quote(rep["id"]) + "/prefetch"
    wcvp_knows = bool(ctx.wcvp and ctx.wcvp.available)
    status, r = live_server.json("POST", url, {}, {"X-PBI": "1"})
    if wcvp_knows:                       # the import asked nothing; the prefetch asks both
        assert status == 202 and r["missing"] == 2 and r["job_id"]
        job = ctx.jobs.get(r["job_id"])
        assert job.wait(10) and job.state == "done", job.to_dict()
        assert job.result["queried"] == 2 and sorted(asked) == ["Ficus hirta", "Rhodomyrtus tomentosa"]
        assert job.to_dict()["stages"][0]["key"] == "gbif"
    status, r = live_server.json("POST", url, {}, {"X-PBI": "1"})
    assert status == 200 and r == {"job_id": None, "missing": 0}
    assert live_server.json("POST", "/api/checklists/nope-0000/prefetch", {}, {"X-PBI": "1"})[0] == 404

    from fakes import make_jpeg
    for i in range(3):
        make_jpeg(tmp_path / "trip" / f"IMG_{i}.jpg", gps=(22.56, 114.5), noise_seed=i)
    status, c = live_server.json("POST", "/api/checklists/inat/center", {"folder": f'"{tmp_path / "trip"}"'},
                                 {"X-PBI": "1"})
    assert status == 200 and (c["lat"], c["lng"], c["with_gps"], c["radius_km"]) == (22.56, 114.5, 3, 20), c
    for bad in ({}, {"folder": 3}, {"folder": str(tmp_path / "nope")}, {"folder": str(_no_gps(tmp_path))}):
        status, err = live_server.json("POST", "/api/checklists/inat/center", bad, {"X-PBI": "1"})
        assert status == 400 and err["error"]["code"] == "BAD_INPUT", (bad, err)
