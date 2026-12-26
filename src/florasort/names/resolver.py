"""Name resolution shared by every module: accepted names (WCVP first, GBIF as fallback), species
identity keys for merging synonyms, Chinese family names and remote Chinese common names.

Key semantics are the legacy plant-id ``names.py`` ones:
  same_species_keys(name)  {"w:<WCVP id>", "g:<GBIF speciesKey>"} or {"n:<name>"}; two names are
                           the same species when their key sets intersect;
  canonical_key(name)      one key per species: WCVP id, else GBIF key, else the name.
"""
from __future__ import annotations

import logging
import threading
from typing import Iterable

from ..errors import Cancelled
from .gbif import SPECIES_RANKS, Gbif
from .inat import INat
from .parse import parse_genus
from .wcvp import begins, name_words
from .zh import clean_cn

log = logging.getLogger(__name__)

INAT_NS = "inat_zh"
WIKIDATA_CN_NS = "wikidata_cn"          # as in latin.py
TAXONCLEAN_NS = "taxonclean"
TAXONCLEAN_UNMATCHED = "_unmatched"     # sources.botai negative-cache marker
_MEMO_MAX = 100_000


def _cjk(text) -> bool:
    return isinstance(text, str) and any("一" <= ch <= "鿿" for ch in text)


def taxonclean_cn(rec: dict | None) -> str:
    """Chinese common name of a Bot.TaxonClean record ("" for none / "nan")."""
    if not isinstance(rec, dict):
        return ""
    cn = rec.get("common_name")
    if not isinstance(cn, str) or cn.strip().lower() in ("", "nan", "none", "null"):
        return ""
    return cn.strip() if _cjk(cn) else ""


class NameResolver:
    def __init__(self, wcvp, gbif: Gbif, inat: INat, kv, family_zh: dict, botai=None, *, config=None):
        self.wcvp = wcvp
        self.gbif = gbif
        self.inat = inat
        self.kv = kv
        self.family_zh = dict(family_zh or {})
        self.botai = botai
        self.config = None            # set by attach_config (Library does it when built)
        self._keys: dict[str, frozenset] = {}
        self._tc_missing: set[str] = set()   # names TaxonClean had no answer for (this session)
        self.taxonclean_error = ""           # why the last TaxonClean call failed ("" = it did not)
        self._lock = threading.Lock()
        self._tidy: dict[tuple, str] = {}    # (Chinese name as answered, simplify) -> as shown
        self.attach_config(config)

    # -- backends (each tolerant of a missing component) -------------------------------------------
    def _wcvp(self, name: str) -> dict | None:
        try:
            if not self.wcvp:
                return None
            hit = self.wcvp.lookup(name)
            words = (name or "").split()
            if hit is None and len(words) == 2:      # "Citrus sinensis": WCVP writes hybrids with a sign
                hit = self.wcvp.lookup(f"{words[0]} × {words[1]}")
            return hit
        except Exception:
            log.exception("WCVP lookup failed")
            return None

    def genus_family(self, genus: str) -> str:
        """Family of a genus by WCVP, "" when it does not know the genus."""
        try:
            return self.wcvp.genus_family(genus) if self.wcvp else ""
        except Exception:
            log.exception("WCVP genus lookup failed")
            return ""

    def genus_label(self, name: str) -> dict | None:
        """parse_genus for a name that stands for a genus: it says "sp.", or WCVP knows the genus."""
        g = parse_genus(name)
        return g if g and (g["marked"] or self.genus_family(g["genus"])) else None

    def chinese_genus(self, genus: str) -> str:
        """Chinese name of a genus from iNaturalist (cached), "" when it has none."""
        try:
            return clean_cn(self.inat.chinese_name(genus, rank="genus")) if self.inat and genus else ""
        except Exception:
            log.exception("iNaturalist genus lookup failed")
            return ""

    def in_wcvp(self, name: str) -> bool:
        """True when the bundled WCVP knows the name (accepted or synonym); never goes online."""
        return bool((name or "").strip()) and self._wcvp(name.strip()) is not None

    def _gbif(self, name: str) -> dict:
        try:
            return self.gbif.match(name) if self.gbif else {}
        except Exception:
            log.exception("GBIF match failed")
            return {}

    def attach_config(self, config) -> None:
        """Follow the live settings: botai.taxonclean here, names.gbif_online / names.inat_zh in
        the GBIF and iNaturalist clients (app.build_context passes them as plain bools)."""
        if config is None:
            return
        self.config = config
        if isinstance(self.gbif, Gbif):
            self.gbif._online = lambda: bool(config.get("names.gbif_online", True))
        if isinstance(self.inat, INat):
            self.inat._enabled = lambda: bool(config.get("names.inat_zh", True))

    def taxonclean_enabled(self) -> bool:
        if not self.botai:
            return False
        try:
            if self.config is not None and not self.config.get("botai.taxonclean", True):
                return False
            return bool(self.botai.configured())
        except Exception:
            return False

    # -- public API (SPEC 5.2) -------------------------------------------------------------------------
    def gbif_todo(self, names: Iterable[str]) -> list[str]:
        """The names GBIF has not answered yet (none when GBIF is missing or switched off)."""
        if not self.gbif or not self.gbif.online:
            return []
        try:
            return self.gbif.missing(names)
        except Exception:
            log.exception("GBIF cache lookup failed")
            return []

    def prefetch(self, names: Iterable[str], *, unknown_only: bool = False, job=None,
                 stage: tuple[str, str] | None = None) -> dict:
        """Warm the GBIF cache for many names at once (parallel requests for the uncached ones).
        ``unknown_only`` skips names WCVP already resolves (enough for accepted / canonical_key;
        same_species_keys still asks GBIF for them). With a job, ``stage`` = (key, label) starts
        with total = the names still to ask (nothing starts when all are cached) and a cancel
        request stops it. Returns {"names", "queried", "failed"} (failed = no answer this time,
        e.g. GBIF unreachable; asked again next time)."""
        uniq = sorted({n.strip() for n in names if n and n.strip()})
        if unknown_only:
            uniq = [n for n in uniq if not self._wcvp(n)]
        out = {"names": len(uniq), "queried": 0, "failed": 0}
        todo = self.gbif_todo(uniq) if uniq else []
        if not todo:
            return out
        if job is not None and stage:
            job.stage(stage[0], stage[1], total=len(todo))
        try:
            got = self.gbif.match_many(todo, job=job)
        except Cancelled:
            raise
        except Exception:
            log.exception("GBIF prefetch failed")
            got = {}
        out["queried"] = len(todo)
        out["failed"] = sum(1 for n in todo if "error" in (got.get(n) or {"error": ""}))
        return out

    def _known(self, name: str) -> dict | None:
        """The WCVP record of a name. One that WCVP does not list ("Laurocerasus phaeosticta", "Trema orientalis")
        is looked up under the species GBIF takes it for ("Prunus phaeosticta", "Trema orientale"): else a plant
        would count as two when one source uses the old name or another spelling."""
        w = self._wcvp(name)
        if w or not name:
            return w
        m = self._gbif(name)
        species = m.get("species") if m.get("rank") in SPECIES_RANKS else None
        return self._wcvp(species) if species and species != name else None

    def accepted(self, name: str) -> dict:
        """Accepted species name and APG IV family: {"name","family","genus","source":"WCVP|GBIF|"}.
        For a plant named only to its genus: "Ficus sp." and the family of the genus."""
        name = (name or "").strip()
        g = self.genus_label(name)
        if g:
            family = self.genus_family(g["genus"])
            if family:
                return {"name": g["species"], "family": family, "genus": g["genus"], "source": "WCVP"}
            m = self._gbif(g["genus"])          # mosses and the like are not in WCVP
            family = (m.get("family") or "") if m.get("rank") == "GENUS" else ""
            return {"name": g["species"], "family": family, "genus": g["genus"], "source": "GBIF" if family else ""}
        w = self._known(name)
        if w:
            return {"name": w["name"], "family": w["family"], "genus": w["genus"], "source": "WCVP"}
        m = self._gbif(name) if name else {}
        if m.get("rank") in SPECIES_RANKS and m.get("species"):
            return {"name": m["species"], "family": m.get("family") or "", "genus": m.get("genus") or "",
                    "source": "GBIF"}
        return {"name": name, "family": "", "genus": name.split()[0] if name else "", "source": ""}

    def same_species_keys(self, name: str) -> set[str]:
        name = (name or "").strip()
        hit = self._keys.get(name)
        if hit is not None:
            return set(hit)
        g = self.genus_label(name)
        if g:                       # the same as the same words only: "Ficus sp. 1" is not "Ficus sp. 2"
            return {"n:" + g["species"].lower()}
        keys: set[str] = set()
        w = self._known(name)
        if w:
            keys.add(f"w:{w['id']}")
        m = self._gbif(name) if name else {}
        k = Gbif.species_key(m)
        if k is not None:
            keys.add(f"g:{k}")
        keys = keys or {"n:" + name}
        if "error" not in m:   # answers built while GBIF was unreachable are not memoized
            if len(self._keys) >= _MEMO_MAX:
                self._keys.clear()
            self._keys[name] = frozenset(keys)
        return keys

    def canonical_key(self, name: str) -> str:
        """WCVP accepted id, else GBIF key, else the name (a name WCVP knows never triggers a GBIF request)."""
        name = (name or "").strip()
        w = self._known(name)
        if w:
            return f"w:{w['id']}"
        keys = self.same_species_keys(name)
        for prefix in ("w:", "g:", "n:"):
            hit = sorted(k for k in keys if k.startswith(prefix))
            if hit:
                return hit[0]
        return "n:" + name

    def genus_keys(self, name: str) -> set[str]:
        name = (name or "").strip()
        keys = {"n:" + (name.split()[0] if name else "")}
        w = self._wcvp(name)
        if w:
            keys.add("n:" + w["genus"])
        g = self._gbif(name).get("genusKey") if name else None
        if g is not None:
            keys.add(f"g:{g}")
        return keys

    def chinese_family(self, family: str) -> str:
        """Chinese name of a family: resources/family_zh.json first, then iNaturalist (cached)."""
        family = (family or "").strip()
        if not family:
            return ""
        cn = self.family_zh.get(family)
        if cn:
            return cn
        try:
            return clean_cn(self.inat.chinese_name(family, rank="family")) if self.inat else ""
        except Exception:
            log.exception("iNaturalist family lookup failed")
            return ""

    family_cn = chinese_family

    # -- Chinese common names (remote part of the priority list) ------------------------------------
    def _variants(self, sci: str) -> list[str]:
        acc = self.accepted(sci)["name"]
        return list(dict.fromkeys(n for n in (sci, acc) if n))

    def _cached_cn(self, variants: list[str], tc: dict) -> tuple[str, str] | None:
        for n in variants:
            cn = taxonclean_cn(tc.get(n))
            if cn:
                return cn, "taxonclean"
        for n in variants[::-1]:      # accepted name first, as legacy asked iNaturalist
            cn = self.inat.cached(n) if self.inat else None
            if cn:
                return cn, "inat"
        return None

    def _taxonclean(self, names: list[str]) -> dict[str, dict]:
        """TaxonClean records for names (cached ones from kv; the rest asked in batches when
        enabled). Failures are logged and give no records."""
        names = [n for n in dict.fromkeys(names) if n]
        # BotAIClient keeps negative answers as {"_unmatched": date} in the same namespace and
        # decides itself when they expire, so those names are handed back to it
        out = {k: v for k, v in self.kv.get_many(TAXONCLEAN_NS, names).items()
               if isinstance(v, dict) and TAXONCLEAN_UNMATCHED not in v}
        todo = [n for n in names if n not in out and n not in self._tc_missing]
        if todo and self.taxonclean_enabled():
            failed = False
            try:
                got = self.botai.taxon_match(todo) or {}
            except Exception as exc:
                self.taxonclean_error = str(getattr(exc, "message", exc))
                log.warning("TaxonClean failed: %s (%s)", self.taxonclean_error, getattr(exc, "detail", "") or "")
                # names are sent in batches: the ones answered before the failure are cached already
                got, failed = self.kv.get_many(TAXONCLEAN_NS, todo), True
            got = {k: v for k, v in got.items() if isinstance(v, dict) and TAXONCLEAN_UNMATCHED not in v}
            if got:
                try:
                    self.kv.put_many(TAXONCLEAN_NS, got)
                except Exception:
                    log.exception("cannot cache TaxonClean answers")
            out.update(got)
            if not failed:                 # after a failure the rest was never answered: ask again later
                with self._lock:
                    self._tc_missing.update(n for n in todo if n not in got)
        return out

    def taxonclean_names(self, names: list[str]) -> dict[str, str]:
        """{sci: Chinese name} from TaxonClean alone (cached, then asked when it is enabled)."""
        variants = {n: self._variants(n) for n in dict.fromkeys(names) if n}
        tc = self._taxonclean([v for vs in variants.values() for v in vs])
        out = {n: next((taxonclean_cn(tc.get(v)) for v in vs if taxonclean_cn(tc.get(v))), "") for n, vs in variants.items()}
        return {n: cn for n, cn in out.items() if cn}

    def known_names(self) -> dict[str, str]:
        """{scientific name: Chinese name} of every species that was looked up before, tidied as everywhere."""
        out = {}
        try:
            out = {k: v["cn"] for k, v in self.kv.items(WIKIDATA_CN_NS).items() if isinstance(v, dict) and v.get("cn")}
            out.update({k: v for k, v in self.kv.items(INAT_NS).items() if isinstance(v, str) and _cjk(v)})
            out.update({k: cn for k, v in self.kv.items(TAXONCLEAN_NS).items() if (cn := taxonclean_cn(v))})
        except Exception:
            log.exception("cannot read the known names")
        simplify = bool(self.config.get("names.simplify_cn", True)) if self.config else True
        for k, v in out.items():
            hit = self._tidy.get((v, simplify))
            out[k] = hit if hit is not None else self._tidy.setdefault((v, simplify), clean_cn(v, simplify=simplify))
        return out

    def find(self, text: str, extra: dict[str, str] | None = None, limit: int = 8) -> list[dict]:
        """Species whose name fits what was typed so far: [{"sci", "cn"}]. A part of the Chinese name, or
        the beginnings of the words of the scientific one ("ery aus"). Chinese names come from extra
        (checklists, library) and earlier lookups, scientific ones from WCVP too. A whole genus name
        gives "Ficus sp." too, last and with "genus": True."""
        text = " ".join((text or "").split())
        known = {sci: cn for sci, cn in {**self.known_names(), **(extra or {})}.items() if len(name_words(sci)) > 1}   # no families
        if _cjk(text):
            hits = [(cn != text, not cn.startswith(text), len(cn), sci not in (extra or {}), sci) for sci, cn in known.items() if text in cn]
            out, seen = [], set()
            for *_order, sci in sorted(hits)[:limit * 4]:           # one species under its old and its accepted name: once
                accepted = (self._wcvp(sci) or {}).get("name") or sci
                if (accepted, known[sci]) not in seen and len(out) < limit:
                    seen.add((accepted, known[sci]))
                    out.append({"sci": sci, "cn": known[sci], **({"accepted": accepted} if accepted != sci else {})})
            return out
        typed = name_words(text)
        if not typed or len(typed[0]) < 2:
            return []
        out = sorted(sci for sci in known if begins(name_words(sci), typed))
        if len(out) < limit and self.wcvp:
            try:
                out += [n for n in self.wcvp.search(typed) if n not in known]
            except Exception:
                log.exception("WCVP search failed")
        hits = [{"sci": sci, "cn": known.get(sci, "")} for sci in out[:limit]]
        genus = typed[0].capitalize()
        if (len(typed) == 1 or len(typed) == 2 and typed[1].rstrip(".") in ("s", "sp", "spp")) and self.genus_family(genus):
            cn = (self.inat.cached(genus) if self.inat else "") or ""
            hits = [*hits[:limit - 1], {"sci": f"{genus} sp.", "cn": clean_cn(cn), "genus": True}]
        return hits

    def find_online(self, text: str) -> list[dict]:
        """Species iNaturalist knows by a Chinese name, under their accepted names: [{"sci", "cn"}].
        Raises requests errors."""
        text = " ".join((text or "").split())
        if len(text) < 2 or not _cjk(text) or not self.inat:
            return []
        out: dict[str, dict] = {}
        for sci, cn in self.inat.search_cn(text):
            name = self.accepted(sci)["name"] or sci
            out.setdefault(name, {"sci": name, "cn": cn})
        return list(out.values())

    def chinese_name(self, sci: str, *, remote: bool = True) -> tuple[str, str]:
        """(cn, source) for one name, source "taxonclean" | "inat" | "": cached TaxonClean, cached
        iNaturalist, then (remote=True) TaxonClean when a BotAI key is set and enabled, then
        iNaturalist for the accepted name and the name itself."""
        r = self.remote_cn([sci], budget=1 if remote else 0, allow_taxonclean=remote)
        return r.get((sci or "").strip(), ("", ""))

    def remote_cn(self, names: list[str], budget: int, *, allow_taxonclean: bool = True,
                  job=None) -> dict[str, tuple[str, str]]:
        """{sci: (cn, source)} for the names that got a Chinese name. Cached answers are free; then
        one batched TaxonClean pass (BotAI key set and botai.taxonclean on), then iNaturalist for
        at most ``budget`` names (about 1 s each). Every answer is cached."""
        uniq = list(dict.fromkeys(n.strip() for n in names if n and n.strip()))
        if not uniq:
            return {}
        variants = {n: self._variants(n) for n in uniq}
        all_names = [v for vs in variants.values() for v in vs]
        tc = {k: v for k, v in self.kv.get_many(TAXONCLEAN_NS, all_names).items() if isinstance(v, dict)}
        out: dict[str, tuple[str, str]] = {}
        todo: list[str] = []
        for n in uniq:
            hit = self._cached_cn(variants[n], tc)
            if hit:
                out[n] = hit
            else:
                todo.append(n)
        if todo and allow_taxonclean and self.taxonclean_enabled():
            tc = self._taxonclean([v for n in todo for v in variants[n]])
            rest = []
            for n in todo:
                cn = next((taxonclean_cn(tc.get(v)) for v in variants[n] if taxonclean_cn(tc.get(v))), "")
                if cn:
                    out[n] = (cn, "taxonclean")
                else:
                    rest.append(n)
            todo = rest
        if todo and budget > 0 and self.inat and self.inat.enabled:
            # known to have none there ("" is cached): must not use up the lookups of a later run
            todo = [n for n in todo if any(self.inat.cached(v) is None for v in variants[n])][:budget]
            for i, n in enumerate(todo):
                if job is not None:
                    job.check()
                    job.progress(message=f"iNaturalist 中文名 {i + 1}/{len(todo)}：{n}")
                cn = ""
                for v in variants[n][::-1]:   # accepted name first, then the name itself
                    cn = self.inat.chinese_name(v)
                    if cn:
                        break
                if cn:
                    out[n] = (cn, "inat")
        return out
