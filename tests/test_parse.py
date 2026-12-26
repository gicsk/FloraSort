"""names.parse: folder / checklist name parsing (ported from legacy index_archive)."""
from __future__ import annotations

import pytest

from florasort.names.parse import FAMILY_DIR, NOT_EPITHETS, has_cjk, is_family_dir, parse_genus, parse_name


@pytest.mark.parametrize("text, species, infra, cn", [
    ("Cymbidium ensifolium 建兰", "Cymbidium ensifolium", "", "建兰"),
    ("文心兰 Oncidium sphacelatum Lindl", "Oncidium sphacelatum", "", "文心兰"),
    ("Ficus hirta", "Ficus hirta", "", ""),
    ("Ficus pumila var. awkeotsang 爱玉子", "Ficus pumila", "var. awkeotsang", "爱玉子"),
    ("Abrus pulchellus subsp. cantoniensis 广州相思子", "Abrus pulchellus", "subsp. cantoniensis", "广州相思子"),
    ("Rhododendron simsii f. albiflorum", "Rhododendron simsii", "f. albiflorum", ""),
    ("Mentha × piperita 胡椒薄荷", "Mentha piperita", "", "胡椒薄荷"),
    ("Citrus x sinensis 甜橙", "Citrus sinensis", "", "甜橙"),             # ASCII x as the hybrid sign
    ("Nepenthes x ventrata 红瓶猪笼草", "Nepenthes ventrata", "", "红瓶猪笼草"),
    ("Platanus ×hispanica", "Platanus hispanica", "", ""),
    ("Ficus xanthoxyla 黄木榕", "Ficus xanthoxyla", "", "黄木榕"),          # an epithet starting with x
    ("Ipomoea pes-caprae 厚藤", "Ipomoea pes-caprae", "", "厚藤"),
    ("12 粗叶榕 Ficus hirta（野外）", "Ficus hirta", "", "粗叶榕野外"),
    # who took the photo, after a hyphen: neither part of the epithet nor of the Chinese name
    ("横蒴苣苔 Beccarinda tonkinensis-张三 (1)", "Beccarinda tonkinensis", "", "横蒴苣苔"),
    ("Beccarinda tonkinensis 横蒴苣苔-张三", "Beccarinda tonkinensis", "", "横蒴苣苔"),
    ("Beccarinda tonkinensis-横蒴苣苔-张三 (3)", "Beccarinda tonkinensis", "", "横蒴苣苔"),
    ("Beccarinda tonkinensis-横蒴苣苔", "Beccarinda tonkinensis", "", "横蒴苣苔"),
    ("Ficus sarmentosa var. henryi-珍珠莲", "Ficus sarmentosa", "var. henryi", "珍珠莲"),
    ("横蒴苣苔 Beccarinda tonkinensis -大雾岭-李四 (1)", "Beccarinda tonkinensis", "", "横蒴苣苔"),
    ("Cyclea hypoglauca 粉叶轮环藤 (4)-王五-黑石顶", "Cyclea hypoglauca", "", "粉叶轮环藤"),
    ("罗坑-Ficus hirta-粗叶榕", "Ficus hirta", "", "罗坑粗叶榕"),              # which of them is the plant's name?
    ("罗坑-粗叶榕 Ficus hirta (1)", "Ficus hirta", "", "罗坑粗叶榕"),          # never only the place
    ("Ficus hirta 桑科-粗叶榕", "Ficus hirta", "", "桑科粗叶榕"),
    ("Polygonum c-album", "Polygonum c-album", "", ""),
])
def test_parse_name(text, species, infra, cn):
    r = parse_name(text)
    assert r == {"genus": species.split()[0], "species": species, "infra": infra, "cn_name": cn}


@pytest.mark.parametrize("text", ["Ficus sp.", "Ficus spp", "Ficus cf. hirta", "Ficus aff. hirta", "Aster ssp. x", "粗叶榕",
                                  "ficus hirta", "", "IMG 0001", "Ficus", "Ficus x", "Ficus x 粗叶榕", "Ficus sp-张三"])
def test_parse_name_rejects(text):
    assert parse_name(text) is None


def test_not_epithets_unchanged():
    assert NOT_EPITHETS == {"sp", "spp", "cf", "aff", "var", "subsp", "ssp", "and", "x"}


def test_first_binomial_wins():
    assert parse_name("Ficus hirta or Ficus pumila")["species"] == "Ficus hirta"


@pytest.mark.parametrize("name, expected", [
    ("兰科 Orchidaceae", True), ("蕨类植物", True), ("红树林植物", True), ("II 蕨类 鳞毛蕨科", True),
    ("3-地区植物", False), ("罗坑--已鉴定植物", False), ("2021 云开山", False), ("Ficus hirta 粗叶榕", False),
])
def test_is_family_dir(name, expected):
    assert is_family_dir(name) is expected


def test_family_dir_regex():
    m = FAMILY_DIR.match("无患子科 Sapindaceae")
    assert m and m.group("cn") == "无患子科" and m.group("latin") == "Sapindaceae"
    m = FAMILY_DIR.match("IV 兰科")
    assert m and m.group("cn") == "兰科" and m.group("latin") is None
    assert FAMILY_DIR.match("Ficus hirta 粗叶榕") is None


def test_has_cjk():
    assert has_cjk("粗叶榕") and has_cjk("Ficus 榕") and not has_cjk("Ficus hirta") and not has_cjk("")


@pytest.mark.parametrize("text, label, marked, cn", [
    ("Ficus", "Ficus sp.", False, ""), ("Ficus sp.", "Ficus sp.", True, ""), ("Ficus sp", "Ficus sp.", True, ""),
    ("Ficus spp.", "Ficus sp.", True, ""), ("Ficus sp. 1", "Ficus sp. 1", True, ""), ("Ficus sp.2", "Ficus sp. 2", True, ""),
    ("Ficus sp. 榕属", "Ficus sp.", True, "榕属"), ("榕属 Ficus", "Ficus sp.", False, "榕属"),
])
def test_parse_genus(text, label, marked, cn):
    assert parse_genus(text) == {"genus": "Ficus", "species": label, "marked": marked, "cn_name": cn}


@pytest.mark.parametrize("text", ["Ficus hirta", "Ficus cf. hirta", "Ficus L.", "DCIM", "ficus sp.", "粗叶榕", "", None])
def test_parse_genus_rejects(text):
    assert parse_genus(text) is None
