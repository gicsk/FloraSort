"""Tests for tools/make_wcvp_db.py, the bundled data_bundled/wcvp.sqlite and resources/family_zh.json."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data_bundled" / "wcvp.sqlite"
FAMILY_ZH = ROOT / "src" / "florasort" / "resources" / "family_zh.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("make_wcvp_db", ROOT / "tools" / "make_wcvp_db.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mk = _load_tool()


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


@pytest.fixture(scope="module")
def db():
    if not DB.exists():
        pytest.skip("data_bundled/wcvp.sqlite 未构建（运行 tools/make_wcvp_db.py）")
    con = _ro(DB)
    yield con
    con.close()


def test_built_db_resolves_schefflera_heptaphylla(db):
    rows = db.execute(
        "SELECT t.status, a.name, a.status, a.family FROM taxon t JOIN taxon a ON a.id = t.accepted_id "
        "WHERE t.name = ?", ("Schefflera heptaphylla",)).fetchall()
    assert rows, "Schefflera heptaphylla missing from wcvp.sqlite"
    synonym, accepted = mk.STATUS_CODES["Synonym"], mk.STATUS_CODES["Accepted"]
    assert (synonym, "Heptapleurum heptaphyllum", accepted, "Araliaceae") in rows
    hit = mk.lookup(db, "Schefflera heptaphylla")
    assert hit["name"] == "Heptapleurum heptaphyllum" and hit["status_in"] == "Synonym"
    assert hit["family"] == "Araliaceae" and hit["genus"] == "Heptapleurum"


def test_built_db_meta_and_codes(db):
    meta = dict(db.execute("SELECT key, value FROM meta"))
    assert meta["schema"] == str(mk.SCHEMA_VERSION)
    assert json.loads(meta["rank_codes"]) == mk.RANK_CODES
    codes = json.loads(meta["status_codes"])
    assert all(codes[k] == v for k, v in mk.STATUS_CODES.items())
    ranks = {r for (r,) in db.execute("SELECT DISTINCT rank FROM taxon")}
    assert ranks <= set(mk.RANK_CODES.values())
    assert int(meta["rows"]) == db.execute("SELECT count(*) FROM taxon").fetchone()[0] > 1_000_000
    assert mk.lookup(db, "Ficus hirta") is not None  # selftest relies on this
    assert mk.lookup(db, "Callerya reticulata")["name"] == "Wisteriopsis reticulata"
    with pytest.raises(sqlite3.OperationalError):
        db.execute("CREATE TABLE x(a)")  # opened read-only


MINI_CSV = """plant_name_id|taxon_rank|taxon_status|family|genus|species|taxon_name|accepted_plant_name_id|homotypic_synonym|parent_plant_name_id|extra
1|Genus|Accepted|Fooaceae|Foo||Foo|1|||
10|Species|Accepted|Fooaceae|Foo|alba|Foo alba|10||1|
11|Variety|Accepted|Fooaceae|Foo|alba|Foo alba var. minor|11||10|
12|Species|Synonym|Fooaceae|Bar|minor|Bar minor|11|T||
20|Species|Accepted|Fooaceae|Foo|nigra|Foo nigra|20||1|
21|Species|Accepted|Fooaceae|Foo|rubra|Foo rubra|21||1|
31|Species|Synonym|Fooaceae|Baz|dubia|Baz dubia|21|||
30|Species|Synonym|Fooaceae|Baz|dubia|Baz dubia|20|||
40|Species|Unplaced|Fooaceae|Qux|incerta|Qux incerta||||
41|proles|Synonym|Fooaceae|Foo|alba|Foo alba proles x|10|||
50|Species|Brand New Status|Fooaceae|Foo|nova|Foo nova|10|||
"""


def test_build_db_from_mini_csv(tmp_path):
    src = tmp_path / "wcvp_names.csv"
    src.write_text(MINI_CSV, encoding="utf-8")
    out = tmp_path / "wcvp.sqlite"
    stats = mk.build_db(src, out)
    assert out.exists() and not (tmp_path / "wcvp.sqlite.tmp").exists()
    assert stats["rows"] == 9  # genus and 'proles' rows dropped
    assert stats["status_codes"]["Brand New Status"] == 100
    con = _ro(out)
    try:
        row = con.execute("SELECT rank, status, accepted_id, parent_id, homotypic FROM taxon WHERE id = 12").fetchone()
        assert row == (mk.RANK_CODES["Species"], mk.STATUS_CODES["Synonym"], 11, None, 1)
        assert con.execute("SELECT accepted_id FROM taxon WHERE id = 40").fetchone() == (None,)
        # synonym of an accepted variety walks up to the species
        assert mk.lookup(con, "Bar minor") == {"id": 10, "name": "Foo alba", "family": "Fooaceae",
                                               "genus": "Foo", "status_in": "Synonym"}
        # equal preference -> first row in CSV order (legacy min()), not lowest id
        assert mk.lookup(con, "Baz dubia")["name"] == "Foo rubra"
        assert mk.lookup(con, " Foo nigra ")["name"] == "Foo nigra"
        assert mk.lookup(con, "Qux incerta") is None  # not accepted and no accepted id
        assert mk.lookup(con, "Foo alba proles x") is None
        assert mk.lookup(con, "Nothing here") is None
        assert mk.lookup(con, "Foo nova")["status_in"] == "Brand New Status"  # decoded via meta
    finally:
        con.close()


def test_family_zh_resource():
    if not FAMILY_ZH.exists():
        pytest.skip("resources/family_zh.json 未生成（运行 tools/make_family_zh.py）")
    data = json.loads(FAMILY_ZH.read_text(encoding="utf-8"))
    assert len(data) > 400
    assert all(isinstance(v, str) and v.endswith("科") for v in data.values())
    assert data["Moraceae"] == "桑科" and data["Araliaceae"] == "五加科"
    assert data["Lythraceae"] == "千屈菜科"
    assert data["Compositae"] == data["Asteraceae"] == "菊科"
    assert data["Leguminosae"] == data["Fabaceae"] == "豆科"
    assert list(data) == sorted(data)


def test_make_family_zh_offline(tmp_path):
    spec = importlib.util.spec_from_file_location("make_family_zh", ROOT / "tools" / "make_family_zh.py")
    fz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fz)
    data = tmp_path / "plant-id" / "data"
    data.mkdir(parents=True)
    (data / "zh_names.json").write_text(json.dumps(
        {"Lythraceae": "石榴科", "Moraceae": "桑科", "Ficus hirta": "粗叶榕", "Rosaceae": "Rose family"},
        ensure_ascii=False), encoding="utf-8")
    (data / "taxonclean.json").write_text(json.dumps(
        {"a": {"family": "Lythraceae", "family_zh": "千屈菜科"}, "b": {"family": "Lythraceae", "family_zh": "千屈菜科"},
         "c": {"family": "Leguminosae", "family_zh": "豆科"}}, ensure_ascii=False), encoding="utf-8")
    (data / "archive_index.csv").write_text(
        "path,family_folder\nx,III 蝶形花科 Fabaceae\ny,蔷薇科 Rosaceae\nz,杉科 Taxodiaceae\n", encoding="utf-8-sig")
    families = ["Fabaceae", "Lythraceae", "Moraceae", "Rosaceae", "Asteraceae"]
    out, report = fz.build(families, tmp_path / "plant-id", None, None, log=lambda m: None)
    assert out["Lythraceae"] == "千屈菜科"  # TaxonClean beats the iNat-derived zh_names cache
    assert out["Fabaceae"] == out["Leguminosae"] == "豆科"  # via conserved name; archive 蝶形花科 loses
    assert out["Rosaceae"] == "蔷薇科" and out["Moraceae"] == "桑科"
    assert "Taxodiaceae" not in out and "Ficus hirta" not in out and "Asteraceae" not in out
    assert report["missing"] == ["Asteraceae"]
    assert fz._valid("隐瓣藤科(胶藤科)") == "隐瓣藤科" and fz._valid("Rose family") == ""
