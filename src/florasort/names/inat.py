"""Chinese (zh-CN) common names from iNaturalist, cached in KvCache namespace "inat_zh"
(key = the scientific name, value = the name or "" when iNaturalist has none; same contents as the
legacy plant-id zh_names.json). iNaturalist asks for about one request per second.

Also: ``species_counts`` lists the species observed around a point (used to generate checklists).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import requests

from ..net import is_shared
from .zh import clean_cn, to_simplified

log = logging.getLogger(__name__)

API = "https://api.inaturalist.org/v1"
NS = "inat_zh"
CN_NS = "inat_cn_search"    # Chinese name -> [[scientific name, Chinese name], ...]; only answers with a hit
TIMEOUT = (8, 30)
TYPING_TIMEOUT = (5, 10)    # somebody is waiting at the name field
OFFLINE_BACKOFF_S = 300
VASCULAR_PLANTS = 211194   # iNaturalist taxon id of Tracheophyta
PLANTS = 47126             # Plantae
_SPECIES_RANKS = ("species", "subspecies", "variety", "form", "hybrid")


def _cjk(text: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in text or "")


class INat:
    """``enabled`` may be a bool or a zero-argument callable; when disabled only cached names are
    returned and no request is made."""

    def __init__(self, kv, session_factory: Callable[[], requests.Session], enabled: bool | Callable[[], bool],
                 min_interval: float = 1.0):
        self.kv = kv
        self.session_factory = session_factory
        self._enabled = enabled
        self.min_interval = min_interval
        self._lock = threading.Lock()       # serializes requests (rate limit)
        self._last_call = 0.0
        self._offline_until = 0.0
        self._session: requests.Session | None = None
        self._cn_missing: set[str] = set()   # Chinese names it had no species for (this session)

    @property
    def enabled(self) -> bool:
        try:
            return bool(self._enabled() if callable(self._enabled) else self._enabled)
        except Exception:
            return False

    def cached(self, sci: str) -> str | None:
        """The cached name ("" = known to have none), or None when never asked."""
        hit = self.kv.get(NS, sci) if sci else None
        return hit if isinstance(hit, str) else None

    def _get(self, path: str, params: dict, timeout=TIMEOUT) -> dict:
        """Rate-limited GET (caller holds no lock). Raises on HTTP / network errors."""
        with self._lock:
            if time.monotonic() < self._offline_until:
                raise requests.ConnectionError("iNaturalist 暂时无法连接")
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            if self._session is None or is_shared(self._session):   # shared: new settings apply
                self._session = self.session_factory()
            try:
                r = self._session.get(f"{API}/{path}", params=params, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout):
                self._offline_until = time.monotonic() + OFFLINE_BACKOFF_S
                raise
        r.raise_for_status()
        return r.json()

    def chinese_name(self, sci: str, rank: str | None = None) -> str:
        """Chinese common name for a scientific name, or "" if iNaturalist has none (legacy
        ``names.chinese_name``: only the first result matching the name exactly is considered)."""
        sci = (sci or "").strip()
        if not sci:
            return ""
        hit = self.cached(sci)
        if hit is not None:
            return hit
        if not self.enabled:
            return ""
        params = {"q": sci, "locale": "zh-CN", "per_page": 5, "is_active": "any"}
        if rank:
            params["rank"] = rank
        if rank == "genus":
            params["taxon_id"] = PLANTS         # "Ficus" is a genus of sea snails too
        try:
            data = self._get("taxa", params)
        except Exception as exc:  # network hiccup: don't cache
            log.info("iNaturalist lookup failed for %r: %s", sci, exc)
            return ""
        zh = ""
        for t in data.get("results", []):
            cn = t.get("preferred_common_name") or ""
            if t.get("name") == sci or t.get("matched_term") == sci:
                if _cjk(cn):
                    zh = cn
                break
        try:
            self.kv.put(NS, sci, zh)
        except Exception:
            log.exception("cannot cache iNaturalist answer")
        return zh

    def search_cn(self, text: str) -> list[tuple[str, str]]:
        """[(scientific name, Chinese name)] of the plant species whose Chinese name contains ``text``; one that
        is called exactly so, also as a second name, comes first and with ``text`` as its name. Varieties are left out: their
        names are often those of the species. Raises requests errors. (The "taxa" search matches single characters.)"""
        text = (text or "").strip()
        if not text or text in self._cn_missing:
            return []
        hit = self.kv.get(CN_NS, text)
        if isinstance(hit, list):
            return [(s, c) for s, c in hit]
        if not self.enabled:
            return []
        data = self._get("taxa/autocomplete", {"q": text, "locale": "zh-CN", "taxon_id": PLANTS, "per_page": 30}, TYPING_TIMEOUT)
        want, exact, partly = to_simplified(text), [], []
        for t in data.get("results") or []:
            if t.get("rank") not in ("species", "hybrid") or not t.get("name"):
                continue
            cns = [clean_cn(c) for c in (t.get("preferred_common_name"), t.get("matched_term")) if c and _cjk(c)]
            if want in cns:
                exact.append((t["name"], text))
            elif any(want in c for c in cns):
                partly.append((t["name"], cns[0]))
        out = exact + partly
        if not out:
            self._cn_missing.add(text)
            return []
        try:
            self.kv.put(CN_NS, text, [list(x) for x in out])
        except Exception:
            log.exception("cannot cache iNaturalist answer")
        return out

    def species_counts(self, lat: float, lng: float, radius_km: float, *, taxon_id: int = VASCULAR_PLANTS,
                       quality_grade: str = "research", max_pages: int = 20, job=None) -> list[dict]:
        """Species observed within ``radius_km`` of (lat, lng): [{"sci","cn","count","rank"}],
        most observed first. Raises requests errors (the caller turns them into PbiError)."""
        out: list[dict] = []
        page, pages = 1, 1
        while page <= min(pages, max_pages):
            if job is not None:
                job.check()
            params = {"lat": lat, "lng": lng, "radius": radius_km, "taxon_id": taxon_id,
                      "quality_grade": quality_grade, "locale": "zh-CN", "per_page": 500, "page": page}
            data = self._get("observations/species_counts", params)
            total = int(data.get("total_results") or 0)
            per_page = int(data.get("per_page") or 500) or 500
            pages = max(1, -(-total // per_page))
            for row in data.get("results", []):
                t = row.get("taxon") or {}
                if t.get("rank") not in _SPECIES_RANKS or not t.get("name"):
                    continue
                cn = t.get("preferred_common_name") or ""
                out.append({"sci": t["name"], "cn": cn if _cjk(cn) else "", "count": int(row.get("count") or 0),
                            "rank": t.get("rank")})
            if job is not None:
                job.progress(done=page, total=min(pages, max_pages))
            if not data.get("results"):
                break
            page += 1
        return out

