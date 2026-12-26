"""Scientific-name matching through the GBIF backbone (``/v1/species/match``), cached in
KvCache namespace "gbif" with the legacy plant-id value shape (``FIELDS``).

Different sources use different names for the same plant (e.g. Schefflera heptaphylla vs
Heptapleurum heptaphyllum), so names that WCVP does not know are mapped to GBIF species keys.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable

import requests

from ..net import is_shared

log = logging.getLogger(__name__)

API = "https://api.gbif.org/v1/species/match"
NS = "gbif"
FIELDS = ("usageKey", "speciesKey", "genusKey", "genus", "species", "family", "status", "matchType", "rank")
SPECIES_RANKS = ("SPECIES", "VARIETY", "SUBSPECIES", "FORM")
TIMEOUT = (8, 30)
OFFLINE_BACKOFF_S = 300   # after a connection failure, stop asking for this long


def pick_result(name: str, j: dict) -> dict:
    """Legacy ``names._query`` post-processing of one species/match answer.

    Ambiguous synonyms (e.g. Quisqualis indica) make GBIF fall back to a higher rank; then the
    exact-name species alternative is taken instead, preferring accepted names, homotypic
    transfers (same epithet stem), the same genus, the most frequent target and confidence."""
    if j.get("rank") not in SPECIES_RANKS:
        alts = [a for a in j.get("alternatives", [])
                if a.get("canonicalName") == name and a.get("rank") in SPECIES_RANKS]
        if alts:
            genus, epithet = (name.split() + [""])[:2]
            votes: dict = {}
            for a in alts:
                votes[a.get("species")] = votes.get(a.get("species"), 0) + 1

            def preference(a):
                target = (a.get("species") or "").split()
                same_stem = len(target) > 1 and target[1][:5] == epithet[:5]  # homotypic transfer
                same_genus = bool(target) and target[0] == genus
                return (a.get("status") != "ACCEPTED", not same_stem, not same_genus,
                        -votes[a.get("species")], -a.get("confidence", 0))

            j = min(alts, key=preference)
    return {k: j.get(k) for k in FIELDS}


class Gbif:
    """GBIF backbone matching. ``online`` may be a bool or a zero-argument callable (so a settings
    change applies without rebuilding); offline, only cached answers are returned."""

    def __init__(self, kv, session_factory: Callable[[], requests.Session], online: bool | Callable[[], bool]):
        self.kv = kv
        self.session_factory = session_factory
        self._online = online
        self._mem: dict[str, dict] = {}
        self._local = threading.local()
        self._offline_until = 0.0

    @property
    def online(self) -> bool:
        try:
            return bool(self._online() if callable(self._online) else self._online)
        except Exception:
            return False

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None or is_shared(s):       # shared: the factory hands back the same one until
            s = self._local.session = self.session_factory()     # the proxy / timeout changes
        return s

    def _query(self, name: str) -> dict:
        r = self._session().get(API, params={"name": name, "kingdom": "Plantae", "verbose": "true"},
                                timeout=TIMEOUT)
        r.raise_for_status()
        return pick_result(name, r.json())

    def cached(self, name: str) -> dict | None:
        name = (name or "").strip()
        if name in self._mem:
            return self._mem[name]
        hit = self.kv.get(NS, name) if name else None
        if isinstance(hit, dict):
            self._mem[name] = hit
            return hit
        return None

    def match(self, name: str) -> dict:
        """{FIELDS...} for ``name``; on a network error (not cached) {"error": "..."}."""
        name = (name or "").strip()
        if not name:
            return {"error": "empty name"}
        hit = self.cached(name)
        if hit is not None:
            return hit
        if not self.online:
            return {"error": "GBIF 在线查询已关闭"}
        if time.monotonic() < self._offline_until:
            return {"error": "GBIF 暂时无法连接"}
        try:
            res = self._query(name)
        except (requests.ConnectionError, requests.Timeout) as exc:
            self._offline_until = time.monotonic() + OFFLINE_BACKOFF_S
            log.warning("GBIF unreachable (%s); not asking again for %d s", type(exc).__name__, OFFLINE_BACKOFF_S)
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        except Exception as exc:  # HTTP error / bad JSON: don't cache
            log.info("GBIF match failed for %r: %s", name, exc)
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        self._mem[name] = res
        try:
            self.kv.put(NS, name, res)
        except Exception:
            log.exception("cannot cache GBIF answer")
        return res

    @property
    def reachable(self) -> bool:
        """Online and not backing off after a connection failure."""
        return self.online and time.monotonic() >= self._offline_until

    def missing(self, names) -> list[str]:
        """The names (stripped, de-duplicated) with no cached answer yet; cached ones are loaded
        into memory on the way."""
        uniq = list(dict.fromkeys(n.strip() for n in names if n and n.strip()))
        todo = [n for n in uniq if n not in self._mem]
        if todo:
            for k, v in self.kv.get_many(NS, todo).items():
                if isinstance(v, dict):
                    self._mem[k] = v
        return [n for n in todo if n not in self._mem]

    def match_many(self, names, workers: int = 8, job=None) -> dict:
        """{name: match(name)} for the non-empty names; uncached ones are queried in parallel.
        With a job, progress counts the names asked so far and a cancel request stops waiting
        within about half a second (requests already sent finish in the background)."""
        uniq = list(dict.fromkeys(n.strip() for n in names if n and n.strip()))
        todo = self.missing(uniq)
        out = {n: self._mem[n] for n in uniq if n in self._mem}
        if len(todo) > 1 and self.reachable:
            out.update(self._parallel(todo, workers, job))
        else:
            for i, n in enumerate(todo, 1):
                if job is not None:
                    job.check()
                out[n] = self.match(n)
                if job is not None:
                    job.progress(done=i)
        return {n: out[n] for n in uniq}

    def _parallel(self, todo: list[str], workers: int, job) -> dict:
        pool = ThreadPoolExecutor(max(1, min(workers, len(todo))), thread_name_prefix="pbi-gbif")
        futures = {pool.submit(self.match, n): n for n in todo}
        out: dict[str, dict] = {}
        pending = set(futures)
        try:
            while pending:
                if job is not None:
                    job.check()
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in done:
                    out[futures[f]] = f.result()
                if job is not None and done:
                    job.progress(done=len(out))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return out

    @staticmethod
    def species_key(m: dict) -> int | None:
        """speciesKey of a match, None for a genus-only (or failed) match."""
        return m.get("speciesKey") if m.get("rank") in SPECIES_RANKS else None
