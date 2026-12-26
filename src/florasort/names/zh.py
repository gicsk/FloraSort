"""Chinese common names from remote sources, tidied for display and folder names.

Pl@ntNet's "zh" names mix Simplified and Traditional (Taiwan) names, iNaturalist has a few
Traditional ones too, and some entries hold several names ("茜樹、越南香楠、 亨氏香楠") or an alias
in brackets ("青榨槭(蛇皮枫)"). clean_cn() keeps the first name, without the alias, in Simplified
characters. Names the user wrote (checklists, library folders, typed on the review page) are never
passed through here.

Traditional -> Simplified is Windows' own character mapping (LCMapStringEx), so nothing has to be
bundled. Checked on ~5,900 Simplified plant names (checklists, archive, TaxonClean, families): it
leaves them alone except for 蘋 (槐叶蘋科), which is therefore kept.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys

_LCMAP_SIMPLIFIED_CHINESE = 0x02000000
_KEEP = frozenset("蘋")                     # correct as they are in Simplified plant names
_SPLIT = re.compile(r"\s*[、，,;；/／|]\s*")
_BRACKETS = re.compile(r"\s*[(（\[【〔][^)）\]】〕]*[)）\]】〕]?\s*")
_CJK = re.compile(r"[㐀-䶿一-鿿\U00020000-\U000323af]")

# cn_source values of names that come from a remote service (not from the user's own lists)
REMOTE_SOURCES = frozenset(("plantnet", "baidu", "botclip", "taxonclean", "inat", "wikidata", "llm"))


def to_simplified(text: str) -> str:
    """Traditional characters -> Simplified, one for one; unchanged when Windows cannot map it."""
    if not text or sys.platform != "win32" or not _CJK.search(text):
        return text or ""
    try:
        fn = ctypes.windll.kernel32.LCMapStringEx
        units = len(text.encode("utf-16-le")) // 2      # Windows counts UTF-16 units (𬞟 is two)
        buf = ctypes.create_unicode_buffer(units * 2 + 1)
        n = fn("zh-CN", _LCMAP_SIMPLIFIED_CHINESE, text, units, buf, len(buf), None, None, 0)
        out = buf[:n].encode("utf-16-le", "surrogatepass").decode("utf-16-le")
    except (OSError, AttributeError, UnicodeError):
        return text
    if n != units or len(out) != len(text):             # not one for one: do not risk a garbled name
        return text
    return "".join(a if a in _KEEP else b for a, b in zip(text, out))


def clean_cn(name: str, *, simplify: bool = True) -> str:
    """First name of a remote answer, without bracketed aliases, in Simplified characters."""
    text = " ".join(str(name or "").split())
    if not text:
        return ""
    bare = _BRACKETS.sub(" ", text).strip()
    first = next((p for p in _SPLIT.split(bare or text) if _CJK.search(p)), "") or bare or text
    return to_simplified(first.strip()) if simplify else first.strip()


def best_cn(names, *, simplify: bool = True) -> str:
    """The name to use out of several from one source: one already written in Simplified characters
    (a mainland name) before a converted Traditional one; "" when none has Chinese characters."""
    fallback = ""
    for raw in names or ():
        if not isinstance(raw, str) or not _CJK.search(raw):
            continue
        plain = clean_cn(raw, simplify=False)
        if not simplify or to_simplified(plain) == plain:
            return plain
        fallback = fallback or to_simplified(plain)
    return fallback


def tidy_results(results: dict) -> bool:
    """Tidy the remote names of an already saved results dict in place (batches identified before
    names were cleaned). True when something changed. The folder shown for a candidate follows,
    unless that folder already exists on disk."""
    changed = False
    for g in results.get("groups") or []:
        for c in g.get("candidates") or []:
            cn = c.get("cn")
            if not cn or c.get("cn_source") not in REMOTE_SOURCES:
                continue
            new = clean_cn(cn)
            if not new or new == cn:
                continue
            c["cn"] = new
            changed = True
            target = c.get("target") or ""
            if target and not c.get("target_exists"):
                parent, leaf = os.path.split(target)
                if cn in leaf:
                    c["target"] = os.path.join(parent, leaf.replace(cn, new))
    return changed
