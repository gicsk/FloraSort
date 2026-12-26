"""names.wcvp: build_db on a mini CSV, Wcvp.lookup preference / infraspecific walk-up, and the
bundled data_bundled/wcvp.sqlite."""
from __future__ import annotations

import importlib.util
import random
import sqlite3
from pathlib import Path

import pytest

from florasort.names.wcvp import STATUS_CODES, Wcvp, build_db

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT / "data_bundled" / "wcvp.sqlite"

# Columns in a different order than Kew's file on purpose (the builder looks them up by name).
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
60|Species|Synonym|Fooaceae|Foo|candida|Foo candida|20|||
61|Species|Synonym|Fooaceae|Foo|candida|Foo candida|70|T||
70|Species|Accepted|Fooaceae|Gen|candidum|Gen candidum|70||1|
80|Species|Illegitimate|Fooaceae|Foo|lutea|Foo lutea|21|||
81|Species|Accepted|Fooaceae|Foo|lutea|Foo lutea|81||1|
"""


@pytest.fixture
def mini(tmp_path) -> Wcvp:
    src = tmp_path / "wcvp_names.csv"
    src.write_text(MINI_CSV, encoding="utf-8")
    out = tmp_path / "db" / "wcvp.sqlite"
    calls = []
    stats = build_db(src, out, progress=lambda done, total: calls.append((done, total)))
    assert out.is_file() and not (out.parent / "wcvp.sqlite.tmp").exists()
    assert stats["rows"] == 14 and stats["status_codes"]["Brand New Status"] == 100
    assert calls and calls[-1][0] == calls[-1][1]
    w = Wcvp(out)
    yield w
    w.close()


def test_lookup_accepted_and_synonym(mini):
    assert mini.available
    assert mini.lookup("Foo nigra") == {"id": "20", "name": "Foo nigra", "family": "Fooaceae", "genus": "Foo",
                                        "status_in": "Accepted"}
    assert mini.lookup("  Foo nigra ")["name"] == "Foo nigra"


def test_synonym_of_variety_walks_up_to_species(mini):
    assert mini.lookup("Bar minor") == {"id": "10", "name": "Foo alba", "family": "Fooaceae", "genus": "Foo",
                                        "status_in": "Synonym"}
    assert mini.lookup("Foo alba var. minor")["name"] == "Foo alba"


def test_preference_rules(mini):
    # equal preference: the first row in CSV order wins (legacy min()), not the lowest id
    assert mini.lookup("Baz dubia")["name"] == "Foo rubra"
    # homotypic synonym preferred over a heterotypic one
    assert mini.lookup("Foo candida")["name"] == "Gen candidum"
    # Accepted beats Illegitimate even when the illegitimate row comes first
    assert mini.lookup("Foo lutea") == {"id": "81", "name": "Foo lutea", "family": "Fooaceae", "genus": "Foo",
                                        "status_in": "Accepted"}


def test_unusable_records(mini):
    assert mini.lookup("Qux incerta") is None          # not accepted and no accepted id
    assert mini.lookup("Foo alba proles x") is None    # rank not kept
    assert mini.lookup("Nothing here") is None
    assert mini.lookup("") is None
    assert mini.lookup("Foo nova")["status_in"] == "Brand New Status"   # decoded through meta
    assert mini.lookup("Foo nova")["name"] == "Foo alba"


def test_suggest_and_meta(mini):
    names = [r["name"] for r in mini.suggest("Foo a")]
    assert names[:2] == ["Foo alba", "Foo alba var. minor"]
    assert mini.suggest("Fo") == []
    meta = mini.meta()
    assert meta["schema"] == 1 and meta["rank_codes"]["Species"] == 1
    assert meta["status_codes"]["Accepted"] == STATUS_CODES["Accepted"]


def test_missing_file_is_unavailable(tmp_path):
    w = Wcvp(tmp_path / "nope.sqlite")
    assert not w.available
    assert w.lookup("Ficus hirta") is None and w.suggest("Ficus") == [] and w.meta() == {}


def test_broken_file_is_unavailable(tmp_path):
    bad = tmp_path / "bad.sqlite"
    bad.write_bytes(b"not a database at all" * 100)
    assert not Wcvp(bad).available


def test_read_only_and_non_ascii_path(tmp_path):
    d = tmp_path / "名录 数据"
    d.mkdir()
    src = d / "wcvp_names.csv"
    src.write_text(MINI_CSV, encoding="utf-8")
    build_db(src, d / "wcvp.sqlite")
    w = Wcvp(d / "wcvp.sqlite")
    assert w.lookup("Foo nigra")["id"] == "20"
    with pytest.raises(sqlite3.OperationalError):
        w._con.execute("CREATE TABLE x(a)")
    w.close()
    assert not w.available


# -- bundled database ---------------------------------------------------------------------------------
needs_bundled = pytest.mark.skipif(not BUNDLED.is_file(), reason="data_bundled/wcvp.sqlite not built")


@pytest.fixture(scope="module")
def bundled():
    w = Wcvp(BUNDLED)
    yield w
    w.close()


@needs_bundled
def test_bundled_known_names(bundled):
    assert bundled.available
    hit = bundled.lookup("Schefflera heptaphylla")
    assert hit["name"] == "Heptapleurum heptaphyllum" and hit["family"] == "Araliaceae"
    assert hit["status_in"] == "Synonym"
    assert bundled.lookup("Callerya reticulata")["name"] == "Wisteriopsis reticulata"
    assert bundled.lookup("Wisteriopsis reticulata")["status_in"] == "Accepted"
    assert bundled.lookup("Ficus hirta") is not None             # selftest relies on this
    assert bundled.lookup("Cymbidium ensifolium")["family"] == "Orchidaceae"
    assert bundled.lookup("Plantus imaginarius") is None


@needs_bundled
def test_bundled_matches_reference_lookup(bundled):
    """names.wcvp.Wcvp.lookup == tools/make_wcvp_db.lookup (tested to match legacy) on a sample."""
    spec = importlib.util.spec_from_file_location("make_wcvp_db", ROOT / "tools" / "make_wcvp_db.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    con = sqlite3.connect(BUNDLED.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        status_names = mk.read_status_names(con)
        n = con.execute("SELECT max(rowid) FROM taxon").fetchone()[0]
        rng = random.Random(7)
        ids = [rng.randint(1, n) for _ in range(1500)]
        names = [r[0] for r in con.execute(f"SELECT name FROM taxon WHERE rowid IN ({','.join(map(str, ids))})")]
        names += ["Abies rinzii", "Quisqualis indica", "Ficus hirta", "Schefflera heptaphylla"]
        for name in names:
            ref = mk.lookup(con, name, status_names)
            got = bundled.lookup(name)
            if ref is None:
                assert got is None, name
            else:
                assert got == {**ref, "id": str(ref["id"])}, name
    finally:
        con.close()
