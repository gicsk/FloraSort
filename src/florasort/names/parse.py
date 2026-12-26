"""Scientific names inside folder names and checklist lines (ported unchanged from the legacy
plant-id ``index_archive.py`` / ``archive_lookup.py``).

A label is the first Latin binomial found in the text, e.g. "Cymbidium ensifolium 建兰" or
"文心兰 Oncidium sphacelatum Lindl"; the Chinese characters left over form the Chinese name.
"""
from __future__ import annotations

import re

# The hybrid sign between genus and epithet is "×" or a free-standing ASCII "x" ("Citrus x sinensis");
# x(?=\s) leaves epithets that start with x ("Ficus xanthoxyla") alone.
# A hyphen belongs to an epithet only between two letters: "pes-caprae", but not "tonkinensis-张三".
BINOMIAL = re.compile(
    r"(?P<genus>[A-Z][a-z]+)\s+(?:(?:×|x(?=\s))\s*)?(?P<epithet>[a-z](?:-?[a-z])+)"
    r"(?:\s+(?P<rank>var\.|subsp\.|ssp\.|f\.)\s*(?P<infra>[a-z](?:-?[a-z])+))?"
)
# "-大雾岭-张三 (1)" at the end of a photo's name: where it was taken, and by whom
_NOTE = re.compile(r"\s*[-－–—]\s*[一-鿿]{2,8}(?:\s*[(（]?\d{1,6}[)）]?)?\s*$")
# A plant named only to its genus: "Ficus", "Ficus sp.", "Ficus sp. 1" (numbers keep unnamed species apart)
GENUS_ONLY = re.compile(r"^(?P<genus>[A-Z][a-z]{2,})(?P<sp>\s+spp?\b\.?\s*(?P<no>[A-Za-z0-9][A-Za-z0-9\-]{0,11})?\.?)?$")
NOT_EPITHETS = {"sp", "spp", "cf", "aff", "var", "subsp", "ssp", "and", "x"}
CJK = re.compile(r"[一-鿿]+")
# Top-level family folders such as "兰科 Orchidaceae" or "II 蕨类 ... 科" (archive layout)
FAMILY_DIR = re.compile(r"^(?:[IVX]+\s+)?(?P<cn>[一-鿿]+科)\s*(?P<latin>[A-Z][a-z]+)?")


def is_family_dir(name: str) -> bool:
    """'兰科 Orchidaceae', '蕨类植物', '红树林植物' yes; '3-地区植物', '罗坑--已鉴定植物' no."""
    if re.match(r"^\d", name) or "-" in name:
        return False
    return "科" in name or name.endswith("植物")


def parse_name(text: str) -> dict | None:
    """{"genus", "species", "infra", "cn_name"} for the first binomial in ``text``, else None.

    ``species`` is always the binomial ("Genus epithet"); an infraspecific part goes to ``infra``
    ("var. minor"). ``cn_name`` joins every CJK run outside the matched name, without the place and the
    photographer at the end ("横蒴苣苔 Beccarinda tonkinensis-大雾岭-张三 (1)").
    """
    if not text:
        return None
    m = BINOMIAL.search(text)
    if not m or m.group("epithet") in NOT_EPITHETS:
        return None
    sci = f"{m.group('genus')} {m.group('epithet')}"
    infra = f"{m.group('rank')} {m.group('infra')}" if m.group("infra") else ""
    cn = "".join(CJK.findall(f"{text[:m.start()]} {_without_notes(text[:m.start()], text[m.end():])}"))
    return {"genus": m.group("genus"), "species": sci, "infra": infra, "cn_name": cn}


def _without_notes(before: str, after: str) -> str:
    """What follows the scientific name, without the notes at its end. A last Chinese run stays when the
    plant would have no Chinese name without it: none left but a family's, or one in front that is set off
    by a hyphen too ("罗坑-Ficus hirta-粗叶榕")."""
    front = [] if before.rstrip().endswith(("-", "－", "–", "—")) else CJK.findall(before)
    while m := _NOTE.search(after):
        left = CJK.findall(after[:m.start()]) or front
        if not left or left[-1].endswith("科"):
            break
        after = after[:m.start()]
    return after


def parse_genus(text: str) -> dict | None:
    """{"genus", "species", "marked", "cn_name"} when ``text`` names a plant only to its genus, else None.

    ``species`` is written one way ("Ficus sp.", "Ficus sp. 1"); ``marked``: the text says "sp." itself.
    Any capitalized word looks like a genus, so an unmarked one needs a check against WCVP.
    """
    latin = " ".join(re.sub(r"[()（）【】\[\]，、,;；:：]", " ", CJK.sub(" ", text or "")).split())
    m = GENUS_ONLY.match(latin)
    if not m:
        return None
    no = m.group("no") or ""
    return {"genus": m.group("genus"), "species": f"{m.group('genus')} sp.{' ' + no if no else ''}",
            "marked": bool(m.group("sp")), "cn_name": "".join(CJK.findall(text))}


def has_cjk(text: str) -> bool:
    return bool(text) and CJK.search(text) is not None
