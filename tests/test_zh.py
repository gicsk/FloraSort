"""names.zh: Chinese names from remote sources (Simplified characters, one name, no alias)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from florasort.names.zh import best_cn, clean_cn, tidy_results, to_simplified

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows character mapping")


@pytest.mark.parametrize("raw, want", [
    ("華東瘤足蕨", "华东瘤足蕨"), ("臺灣目賊芋", "台湾目贼芋"), ("裏白懸鉤子", "里白悬钩子"), ("刺桫欏", "刺桫椤"),
    ("茜樹、越南香楠、 亨氏香楠", "茜树"), ("青榨槭(蛇皮枫)", "青榨槭"), ("台湾安息香（烏皮九芎）", "台湾安息香"),
    ("槐叶蘋", "槐叶蘋"), ("泥沼薹草", "泥沼薹草"), ("檵木", "檵木"), ("  建 兰 ", "建 兰"), ("(蛇皮枫)", "(蛇皮枫)"),
    ("田字𬞟", "田字𬞟"), ("𬞟科", "𬞟科"), ("𣗋木蘭", "𣗋木兰"),        # characters above U+FFFF stay whole
    ("Hairy fig", "Hairy fig"), ("", ""), (None, ""),
])
def test_clean_cn(raw, want):
    assert clean_cn(raw) == want


def test_simplified_names_stay_as_they_are():
    families = json.loads((Path(__file__).resolve().parents[1] / "src/florasort/resources/family_zh.json")
                          .read_text(encoding="utf-8"))
    changed = {v: to_simplified(v) for v in families.values() if isinstance(v, str) and to_simplified(v) != v}
    assert not changed and len(families) > 300


def test_best_cn_prefers_a_simplified_name():
    assert best_cn(["hairy fig", "大花咸豐草", "鬼针草"]) == "鬼针草"
    assert best_cn(["hairy fig", "九龍藤", ""]) == "九龙藤"
    assert best_cn(["九龍藤", "龙须藤"], simplify=False) == "九龍藤"
    assert best_cn(["fig", None, 3]) == "" and best_cn(None) == ""


def test_tidy_results_only_touches_remote_names():
    c = {"cn": "華東瘤足蕨", "cn_source": "plantnet", "target": "D:\\p\\Plagiogyria japonica 華東瘤足蕨", "target_exists": False}
    kept = {"cn": "華東瘤足蕨", "cn_source": "checklist", "target": "D:\\p\\x 華東瘤足蕨", "target_exists": False}
    there = {**c, "target_exists": True}
    res = {"groups": [{"candidates": [dict(c), dict(kept), dict(there), {"cn": "", "cn_source": ""}]}, {}]}
    assert tidy_results(res) is True
    a, b, d, _ = res["groups"][0]["candidates"]
    assert a["cn"] == "华东瘤足蕨" and a["target"] == "D:\\p\\Plagiogyria japonica 华东瘤足蕨"
    assert b == kept and d["cn"] == "华东瘤足蕨" and d["target"] == there["target"]      # that folder exists already
    assert tidy_results(res) is False and tidy_results({}) is False
