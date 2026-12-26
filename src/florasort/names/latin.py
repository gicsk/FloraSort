"""Chinese plant names -> scientific names (SPEC 5.2), for a source that answers in Chinese only (Baidu) and for
names the user types; chinese() goes the other way.

In this order, the first that says something:
  1. the scientific name in the encyclopedia text that comes with Baidu's answer ("学名：Ficus hirta Vahl"),
     about two names in three;
  2. the user's own names (checklists, library folders), then the names looked up before, then what the
     group's names stood for the last time;
  3. Wikidata (CC0): the taxa with exactly this Chinese label, else this alias. Only the plant names are
     sent, up to 80 at once; answers are kept for good, "nothing found" for 90 days.
A name that stands for several species is not guessed. Blind test on 455 groups: 97 % of the names got a
scientific one, and the result did not depend on the user's own names.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from datetime import date, timedelta
from typing import Iterable

import requests

from ..net import WITHIN, release
from .parse import BINOMIAL, has_cjk, parse_name

log = logging.getLogger(__name__)

NS = "wikidata_zh"                  # {"hits": [[is label, scientific name], ...], "at": ISO date}
CN_NS = "wikidata_cn"               # by scientific name: {"cn": its Chinese name or "", "at": ISO date}
WIKIDATA = "https://query.wikidata.org/sparql"
LANGS = ("zh", "zh-cn", "zh-hans")
BATCH = 80
TIMEOUT = (6, 25)
MISS_DAYS = 90
FAILURES = 2                        # in a row: Wikidata cannot be reached, it is left alone for the rest of the run, or
BACKOFF_S = 600                     # for so long
SLOW_S = 3                          # for a typed name one failure that took longer is enough
_CALLED = re.compile(r"学名(?:为|是|[一-鿿]{1,8}(?=\s*[（(]))?[\s：:*（(“\"]*")      # what stands before a name


class LatinNames:
    def __init__(self, resolver, kv, session_factory):
        self.resolver = resolver
        self.kv = kv
        self._session_factory = session_factory
        self._failed, self._failed_at = 0, 0.0
        self._typed_failed, self._not_before = 0, 0.0           # the same for names somebody types; a run goes on asking
        self._lock = threading.Lock()

    # -- one name out of several ----------------------------------------------------------------------
    def _species(self, names: Iterable[str]) -> str:
        """The one species a set of scientific names stands for, "" when there is none or several."""
        found = sorted({f"{p['species']} {p['infra']}".strip() for n in names if n and (p := parse_name(n))},
                       key=lambda n: (len(n.split()) > 2, n))
        if not found:
            return ""
        if len({self.resolver.canonical_key(n) for n in found}) > 1:
            keys = [self.resolver.same_species_keys(n) for n in found]
            if not all(k & keys[0] for k in keys):
                return ""
        plain = [n for n in found if len(n.split()) == 2]
        if plain:
            return next((n for n in plain if self.resolver.accepted(n).get("name") == n), plain[0])
        p = parse_name(self.resolver.accepted(found[0]).get("name") or found[0])        # only a variety has this name
        return p["species"] if p else ""

    def in_text(self, text: str) -> str:
        """The scientific name an encyclopedia text begins with: the one that directly follows "学名" ("学名：
        Nepenthes 'Miranda'" is a cultivar, a name further on is about another plant); in a text without
        that word, the first one a taxonomy knows ("Chinese rose" looks the same as a name)."""
        head = (text or "")[:200]
        m = _CALLED.search(head)
        if m:
            m = BINOMIAL.match(head, m.end())
            return (parse_name(m.group(0)) or {}).get("species", "") if m else ""
        p = parse_name(head)
        return p["species"] if p and self.resolver.accepted(p["species"]).get("source") else ""

    def one_name(self, sci_of: dict[str, str]) -> dict[str, str]:
        """The same with one scientific name per species, so that names of one species count together."""
        try:
            self.resolver.prefetch(set(sci_of.values()), unknown_only=True)
        except Exception as exc:
            log.info("prefetch failed: %s", exc)
        first: dict[str, str] = {}
        return {cn: first.setdefault(self.resolver.canonical_key(sci), sci) for cn, sci in sci_of.items()}

    def fresh(self) -> None:
        """A run starts: Wikidata may be tried again."""
        self._failed = 0

    # -- Wikidata ----------------------------------------------------------------------------------------
    def _cached(self, ns: str, names: list[str], key: str, kind: type) -> dict:
        fresh = (date.today() - timedelta(days=MISS_DAYS)).isoformat()
        return {n: v[key] for n, v in self.kv.get_many(ns, names).items()
                if isinstance(v, dict) and isinstance(v.get(key), kind) and (v[key] or str(v.get("at")) >= fresh)}

    def _query(self, query: str, timeout) -> list[dict]:
        """The rows of an answer. Raises RequestException / ValueError."""
        s = self._session_factory()
        try:
            r = s.post(WIKIDATA, data={"query": query}, timeout=timeout, headers={"Accept": "application/sparql-results+json", **({} if timeout == TIMEOUT else {WITHIN: str(SLOW_S)})})
            r.raise_for_status()
            return r.json()["results"]["bindings"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"unexpected answer: {exc}") from None
        finally:
            release(s)

    def _ask(self, names: list[str], timeout) -> dict[str, list]:
        """Wikidata's answer for these Chinese names (also the empty ones)."""
        words = " ".join(f'"{n}"@{lang}' for n in names for lang in LANGS)
        rows = self._query("SELECT DISTINCT ?l ?p ?name WHERE { VALUES ?l { %s } VALUES ?p { rdfs:label skos:altLabel } "
                           "?t ?p ?l ; wdt:P225 ?name . }" % words, timeout)
        out: dict[str, list] = {n: [] for n in names}
        for b in rows:
            hit = [str(b["p"]["value"]).endswith("label"), str(b["name"]["value"])]
            if hit not in out.setdefault(b["l"]["value"], []):
                out[b["l"]["value"]].append(hit)
        return out

    def _ask_chinese(self, names: list[str], timeout) -> dict[str, str]:
        """The Chinese name of these taxa: the label, else a common name, else another name; mainland Chinese first."""
        rows = self._query("SELECT DISTINCT ?name ?p ?l WHERE { VALUES ?name { %s } VALUES ?p { rdfs:label wdt:P1843 skos:altLabel } "
                           '?t wdt:P225 ?name ; ?p ?l . FILTER(STRSTARTS(LANG(?l), "zh")) '
                           # "Pieris" is a genus of butterflies too: a genus needs an identifier of a plant (IPNI, POWO, Tropicos, The Plant List)
                           'FILTER(CONTAINS(?name, " ") || EXISTS { ?t wdt:P961|wdt:P5037|wdt:P960|wdt:P1070 [] }) }' % " ".join(f'"{n}"' for n in names), timeout)
        best: dict[str, tuple] = {}
        for b in rows:
            name, what, cn, lang = b["name"]["value"], str(b["p"]["value"]), str(b["l"]["value"]), b["l"].get("xml:lang")
            rank = (0 if what.endswith("#label") else 1 if what.endswith("P1843") else 2,
                    {"zh-cn": 0, "zh-hans": 1, "zh": 2}.get(lang, 3), cn)
            if has_cjk(cn) and rank < best.get(name, (9,)):
                best[name] = rank
        return {n: best[n][-1] if n in best else "" for n in names}

    def _known_or_asked(self, ns: str, names: Iterable[str], key: str, ask, timeout) -> dict:
        """{name: answer}, from the cache or from Wikidata; the names that could not be asked are missing."""
        names = [n for n in dict.fromkeys(names) if n and not set(n) & set('"\\\r\n')]
        kind = list if key == "hits" else str
        got = self._cached(ns, names, key, kind)
        todo = [n for n in names if n not in got]
        for start in range(0, len(todo), BATCH):
            with self._lock:                # two groups with the same new name: asked once
                chunk = todo[start:start + BATCH]
                got.update(self._cached(ns, chunk, key, kind))
                chunk = [n for n in chunk if n not in got]
                if not chunk:
                    continue
                begun, typed = time.monotonic(), timeout != TIMEOUT
                if self._failed >= FAILURES and begun - self._failed_at < BACKOFF_S or typed and begun < self._not_before:
                    break
                try:
                    found = ask(chunk, timeout)
                except (requests.RequestException, ValueError) as exc:
                    log.warning("Wikidata cannot be asked: %s", exc)
                    now = time.monotonic()
                    if not typed:
                        self._failed, self._failed_at = self._failed + 1, now
                    else:
                        self._typed_failed += 1
                        if self._typed_failed >= FAILURES or now - begun > SLOW_S:
                            self._typed_failed, self._not_before = 0, now + BACKOFF_S
                    break
                self._failed = self._typed_failed = 0
                today = date.today().isoformat()
                self.kv.put_many(ns, {n: {key: found[n], "at": today} for n in chunk})
                got.update({n: found[n] for n in chunk})
        return got

    def wikidata(self, names: Iterable[str], timeout=TIMEOUT) -> tuple[dict[str, list], list[str]]:
        """({Chinese name: [[is label, scientific name], ...]}, the names that could not be asked)."""
        names = [n for n in dict.fromkeys(names) if has_cjk(n) and not set(n) & set('"\\\r\n')]
        got = self._known_or_asked(NS, names, "hits", self._ask, timeout)
        return got, [n for n in names if n not in got]

    def chinese(self, names: Iterable[str], timeout=TIMEOUT) -> dict[str, str]:
        """{scientific name: Chinese name} of those that have one there. Raises nothing."""
        return {n: cn for n, cn in self._known_or_asked(CN_NS, names, "cn", self._ask_chinese, timeout).items() if cn}

    # -- all of it ---------------------------------------------------------------------------------------
    def lookup(self, texts: dict[str, str], own: list[dict[str, set[str]]] = (), timeout=TIMEOUT) -> tuple[dict[str, str], list[str]]:
        """texts: {Chinese name: encyclopedia text or ""}; own: [{Chinese name: scientific names}, ...], the
        most trusted first. -> ({Chinese name: scientific name}, the names Wikidata could not be asked about)."""
        out = {cn: sci for cn, text in texts.items() if (sci := self.in_text(text))}
        for table in own:
            out.update({cn: sci for cn in texts if cn not in out and (sci := self._species(table.get(cn, ())))})
        rest = [cn for cn in texts if cn not in out]
        if not rest:
            return out, []
        hits, unasked = self.wikidata(rest, timeout)
        for cn, found in hits.items():
            sci = self._species(n for label, n in found if label) or self._species(n for _label, n in found)
            if sci:
                out[cn] = sci
        return out, unasked


def by_chinese_name(names: dict[str, str]) -> dict[str, set[str]]:
    """{scientific name: Chinese name} turned round."""
    out: dict[str, set[str]] = {}
    for sci, cn in names.items():
        if sci and cn:
            out.setdefault(cn, set()).add(sci)
    return out
