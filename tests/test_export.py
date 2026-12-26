"""CSV exports (SPEC 7.5): UTF-8 with BOM, groups table and species list."""
from __future__ import annotations

import csv

from florasort.export import GROUP_COLUMNS, SPECIES_COLUMNS, export_groups_csv, export_species_csv


def _cand(sci, cn, family, family_cn, share, evidence, accepted=""):
    return {"sci": sci, "cn": cn, "family": family, "family_cn": family_cn, "share": share,
            "accepted": accepted, "aliases": [], "evidence": evidence}


RESULTS = {
    "batch_id": "2021-8-30-a1b2c3", "folder": r"D:\p\2021-8-30",
    "groups": [
        {"id": 1, "confidence": "高", "calibrated": True,
         "photos": [{"path": r"D:\p\2021-8-30\A.JPG", "time": "2021-08-30 10:12:03", "gps": [22.31, 111.6]},
                    {"path": r"D:\p\2021-8-30\B.JPG", "time": "2021-08-30 10:12:09", "gps": None}],
         "candidates": [_cand("Ficus hirta", "粗叶榕", "Moraceae", "桑科", 0.71,
                              {"Pl@ntNet": {"p": 0.62, "rank": 1}, "BioCLIP·名录内": {"p": 0.93, "rank": 1}}),
                        _cand("Ficus pumila", "薜荔", "Moraceae", "桑科", 0.2, {"Pl@ntNet": {"p": 0.1, "rank": 2}})]},
        {"id": 2, "confidence": "中", "calibrated": False,
         "photos": [{"path": r"D:\p\2021-8-30\C.JPG", "time": "2021-08-30 11:00:00"}],
         "candidates": [_cand("Lantana camara", "马缨丹", "Verbenaceae", "马鞭草科", 0.5, {"Bot.CLIP": {"p": 0.5, "rank": 1}}),
                        _cand("Callerya reticulata", "网络鸡血藤", "Fabaceae", "豆科", 0.3,
                              {"BioCLIP·全库": {"p": 0.3, "rank": 1}}, accepted="Wisteriopsis reticulata")]},
        {"id": 3, "confidence": "低", "calibrated": True,
         "photos": [{"path": r"D:\p\2021-8-30\D.JPG", "time": "2021-08-30 12:00:00"}], "candidates": []},
        {"id": 4, "confidence": "高", "calibrated": True,
         "photos": [{"path": r"D:\p\2021-8-30\E.JPG", "time": "2021-08-30 12:30:00"}],
         "candidates": [_cand("Ficus hirta", "粗叶榕", "Moraceae", "桑科", 0.9, {"Pl@ntNet": {"p": 0.8, "rank": 1}})]},
    ]}
DECISIONS = {
    "1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕", "exclude": [r"D:\p\2021-8-30\B.JPG"],
          "applied": "2026-11-18 10:00:00",
          "moved": [[r"D:\p\2021-8-30\A.JPG", r"D:\p\2021-8-30\Ficus hirta 粗叶榕\A.JPG"]]},
    "2": {"choice": "cand:1", "sci": "Callerya reticulata", "cn": "网络鸡血藤"},
    "3": {"choice": "skip"},
}


def _read(path):
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                     # BOM for Excel
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_groups_csv(tmp_path):
    path = export_groups_csv(RESULTS, DECISIONS, tmp_path)
    assert path.parent == tmp_path and path.name.startswith("2021-8-30-a1b2c3-groups-") and path.suffix == ".csv"
    with open(path, encoding="utf-8-sig", newline="") as fh:
        assert next(csv.reader(fh)) == GROUP_COLUMNS
    rows = {r["group_id"]: r for r in _read(path)}
    g1 = rows["1"]
    assert g1["decision_status"] == "moved" and g1["decided_sci"] == "Ficus hirta" and g1["decided_cn"] == "粗叶榕"
    assert g1["top1_sci"] == "Ficus hirta" and g1["family"] == "Moraceae" and g1["family_cn"] == "桑科"
    assert g1["evidence"] == "Pl@ntNet 0.62#1; BioCLIP·名录内 0.93#1"
    assert g1["n_photos"] == "1" and g1["photos"] == r"D:\p\2021-8-30\A.JPG"      # excluded photo left out
    assert g1["first_time"] == "2021-08-30 10:12:03" and g1["lat"] == "22.31" and g1["lng"] == "111.6"
    assert g1["moved_to"] == r"D:\p\2021-8-30\Ficus hirta 粗叶榕" and g1["calibrated"] == "true"
    g2 = rows["2"]
    assert g2["decision_status"] == "selected" and g2["decided_sci"] == "Callerya reticulata"
    assert g2["top1_sci"] == "Lantana camara" and g2["family"] == "Fabaceae"     # the chosen candidate's family
    assert g2["evidence"] == "BioCLIP·全库 0.30#1" and g2["calibrated"] == "false" and g2["lat"] == ""
    g3 = rows["3"]
    assert g3["decision_status"] == "skip" and g3["top1_sci"] == "" and g3["decided_sci"] == ""
    g4 = rows["4"]
    assert g4["decision_status"] == "none" and g4["decided_sci"] == "" and g4["share"] == "0.9"


def test_species_csv(tmp_path):
    path = export_species_csv(RESULTS, DECISIONS, tmp_path / "out" / "species.csv")
    assert path == tmp_path / "out" / "species.csv"
    with open(path, encoding="utf-8-sig", newline="") as fh:
        assert next(csv.reader(fh)) == SPECIES_COLUMNS
    rows = _read(path)
    assert [r["accepted"] for r in rows] == ["Wisteriopsis reticulata", "Ficus hirta"]   # by family
    fab, mor = rows
    assert fab == {"accepted": "Wisteriopsis reticulata", "cn": "网络鸡血藤", "family": "Fabaceae", "family_cn": "豆科",
                   "n_groups": "1", "n_photos": "1", "status": "selected"}
    assert mor["n_groups"] == "1" and mor["n_photos"] == "1" and mor["status"] == "moved"   # group 4 undecided


def test_species_merges_groups(tmp_path):
    decisions = {**DECISIONS, "4": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕"}}
    rows = _read(export_species_csv(RESULTS, decisions, tmp_path))
    ficus = next(r for r in rows if r["accepted"] == "Ficus hirta")
    assert ficus["n_groups"] == "2" and ficus["n_photos"] == "2" and ficus["status"] == "moved+selected"


def test_other_choice_without_candidate(tmp_path):
    decisions = {"3": {"choice": "other", "sci": "Smilax china", "cn": "菝葜"}}
    rows = _read(export_species_csv(RESULTS, decisions, tmp_path))
    assert rows == [{"accepted": "Smilax china", "cn": "菝葜", "family": "", "family_cn": "", "n_groups": "1",
                     "n_photos": "1", "status": "selected"}]
    groups = {r["group_id"]: r for r in _read(export_groups_csv(RESULTS, decisions, tmp_path))}
    assert groups["3"]["decision_status"] == "selected" and groups["3"]["decided_sci"] == "Smilax china"


def test_empty_batch(tmp_path):
    assert _read(export_groups_csv({"groups": []}, {}, tmp_path)) == []
    assert _read(export_species_csv({"groups": []}, {}, tmp_path)) == []


class _Resolver:
    def accepted(self, name):
        return {"Smilax chinensis": {"name": "Smilax china", "family": "Smilacaceae", "genus": "Smilax", "source": "WCVP"}
                }.get(name, {"name": name, "family": "", "genus": name.split()[0], "source": ""})

    def chinese_family(self, family):
        return {"Smilacaceae": "菝葜科"}.get(family, "")


def test_other_choice_gets_accepted_name_and_family_from_resolver(tmp_path):
    decisions = {"3": {"choice": "other", "sci": "Smilax chinensis", "cn": "菝葜"}}
    rows = _read(export_species_csv(RESULTS, decisions, tmp_path, resolver=_Resolver()))
    assert rows == [{"accepted": "Smilax china", "cn": "菝葜", "family": "Smilacaceae", "family_cn": "菝葜科",
                     "n_groups": "1", "n_photos": "1", "status": "selected"}]
    groups = {r["group_id"]: r for r in _read(export_groups_csv(RESULTS, decisions, tmp_path, resolver=_Resolver()))}
    assert groups["3"]["family"] == "Smilacaceae" and groups["3"]["family_cn"] == "菝葜科"
    assert groups["3"]["decided_sci"] == "Smilax chinensis"                       # what the user typed


def test_out_of_date_candidate_index_falls_back_to_the_name(tmp_path):
    """A moved group keeps cand:N even if its candidates were re-ranked later: trust the name."""
    decisions = {"2": {"choice": "cand:0", "sci": "Callerya reticulata", "cn": "网络鸡血藤",
                       "applied": "2026-11-18 10:00:00", "moved": []}}
    groups = {r["group_id"]: r for r in _read(export_groups_csv(RESULTS, decisions, tmp_path))}
    assert groups["2"]["family"] == "Fabaceae" and groups["2"]["family_cn"] == "豆科"
    rows = _read(export_species_csv(RESULTS, decisions, tmp_path))
    assert [r["accepted"] for r in rows] == ["Wisteriopsis reticulata"]


def test_in_place_group_has_its_folder_and_exclude_ignores_case(tmp_path):
    decisions = {
        "1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕", "exclude": [r"d:\P\2021-8-30\b.jpg"]},
        "2": {"choice": "cand:0", "sci": "Lantana camara", "cn": "马缨丹", "applied": "2026-11-18 10:00:00",
              "moved": [], "in_place": [r"D:\p\2021-8-30\C.JPG"]},
    }
    groups = {r["group_id"]: r for r in _read(export_groups_csv(RESULTS, decisions, tmp_path))}
    assert groups["1"]["n_photos"] == "1" and groups["1"]["photos"] == r"D:\p\2021-8-30\A.JPG"
    assert groups["2"]["decision_status"] == "moved" and groups["2"]["moved_to"] == r"D:\p\2021-8-30"


def test_export_leaves_no_temp_file(tmp_path):
    export_groups_csv(RESULTS, DECISIONS, tmp_path)
    assert not list(tmp_path.glob("*.tmp"))


def test_deleted_photos_are_left_out(tmp_path):
    dec = {**DECISIONS, "2": {**DECISIONS["2"], "deleted": [r"D:\p\2021-8-30\C.JPG"], "gone": True},
           "1": {"choice": "cand:0", "sci": "Ficus hirta", "cn": "粗叶榕", "deleted": [r"d:\p\2021-8-30\a.jpg"]}}
    rows = {r["group_id"]: r for r in _read(export_groups_csv(RESULTS, dec, tmp_path))}
    assert set(rows) == {"1", "3", "4"} and rows["1"]["photos"] == r"D:\p\2021-8-30\B.JPG" and rows["1"]["n_photos"] == "1"
    species = _read(export_species_csv(RESULTS, dec, tmp_path))
    assert [(r["accepted"], r["n_photos"]) for r in species] == [("Ficus hirta", "1")]
