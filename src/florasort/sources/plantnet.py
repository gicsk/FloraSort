"""Pl@ntNet API v2 client (port of plant-id plantnet.py), SPEC 5.3 / 4.6.

Every answer is cached in cache.sqlite (namespace "plantnet") under a key built from the photos'
fingerprints, so a photo keeps its answer after it has been moved into a species folder. An answer
fetched with more results (nb-results 5/10/20) or with related images also serves a smaller
request. "Species not found" (HTTP 404) is a valid answer and is cached too. Uploads are
re-encoded JPEGs without EXIF / GPS.
"""
from __future__ import annotations

import hashlib
import json
import logging
from urllib.parse import quote

import requests

from ..errors import BadInput, NoKey, PbiError, QuotaExhausted, Upstream
from ..imaging import jpeg_bytes
from ..net import release
from . import redact

log = logging.getLogger(__name__)

NS = "plantnet"
KEY_NAME = "plantnet_api_key"
MAX_IMAGES = 5
NB_VARIANTS = (5, 10, 20)       # larger cached answers that can be cut down
IDENTIFY_TIMEOUT = 120
TEST_TIMEOUT = 30


def request_params(nb_results: int, lang: str, related_images: bool) -> dict:
    """The identify query parameters (also part of the cache key; order matters)."""
    return {"nb-results": int(nb_results), "lang": lang,
            "include-related-images": "true" if related_images else "false"}


def cache_key(fps, project: str, nb_results: int, lang: str, related_images: bool) -> str:
    """sha1(json.dumps([sorted(fps), project, params])) — SPEC 4.6 (legacy import uses it too)."""
    src = json.dumps([sorted(fps), project, request_params(nb_results, lang, related_images)])
    return hashlib.sha1(src.encode("utf-8")).hexdigest()


class PlantNetClient:
    API = "https://my-api.plantnet.org/v2"

    def __init__(self, secrets, kv, quota, session_factory):
        self.secrets = secrets
        self.kv = kv
        self.quota = quota
        self._session_factory = session_factory

    # -- key ------------------------------------------------------------------------------------
    def configured(self) -> bool:
        return bool(self.secrets.get(KEY_NAME))

    def _key(self, key: str | None = None) -> str:
        key = (key or "").strip() or self.secrets.get(KEY_NAME)
        if not key:
            raise NoKey("还没有设置 Pl@ntNet API Key（在“设置”页填写）")
        return key

    # -- HTTP -----------------------------------------------------------------------------------
    def _request(self, method: str, url: str, key: str, **kw) -> requests.Response:
        s = self._session_factory()
        try:
            return s.request(method, url, **kw)
        except requests.RequestException as exc:
            raise Upstream("无法连接 Pl@ntNet，请检查网络或代理设置", code="NETWORK",
                           detail=redact(f"{type(exc).__name__}: {exc}", key)[:500]) from None
        finally:
            release(s)          # a shared session stays open: the next call reuses the connection

    def _check(self, r: requests.Response, key: str) -> None:
        status = r.status_code
        if status < 400:
            return
        detail = redact(f"HTTP {status}: {(r.text or '')[:300]}", key)
        if status in (401, 403):
            raise Upstream("Pl@ntNet API Key 无效、已停用或没有权限", code="PLANTNET_AUTH", detail=detail)
        if status == 429:
            self.quota.plantnet_reported(0)
            raise QuotaExhausted("Pl@ntNet 今日鉴定额度已用完", code="PLANTNET_QUOTA", detail=detail)
        raise Upstream(f"Pl@ntNet 返回错误（HTTP {status}）", code="UPSTREAM", detail=detail)

    @staticmethod
    def _json(r: requests.Response, key: str):
        try:
            return r.json()
        except ValueError:
            raise Upstream("Pl@ntNet 返回了无法解析的内容", code="UPSTREAM",
                           detail=redact((r.text or "")[:300], key)) from None

    # -- API ------------------------------------------------------------------------------------
    def test_key(self, key: str | None = None) -> dict:
        """GET /v2/projects: checks a key without spending identification quota."""
        key = self._key(key)
        r = self._request("GET", f"{self.API}/projects", key, params={"api-key": key}, timeout=TEST_TIMEOUT)
        self._check(r, key)
        data = self._json(r, key)
        if isinstance(data, dict):
            data = data.get("projects") or data.get("results") or []
        items = data if isinstance(data, list) else []
        projects = [{"id": p["id"], "title": p.get("title") or p["id"]}
                    for p in items if isinstance(p, dict) and p.get("id")]
        return {"ok": True, "message": "Key 有效", "projects": projects}

    def cached(self, fps, project: str, nb_results: int = 3, lang: str = "zh",
               related_images: bool = True) -> dict | None:
        """A cached answer for the same photos with at least nb_results candidates (and the related
        images when asked for), cut down to nb_results; None when a request would be needed."""
        fps = list(fps)[:MAX_IMAGES]
        variants = [(nb, rel) for nb in (nb_results, *NB_VARIANTS) if nb >= nb_results
                    for rel in ([True] if related_images else [False, True])]
        keys = [cache_key(fps, project, nb, lang, rel) for nb, rel in dict.fromkeys(variants)]
        found = self.kv.get_many(NS, keys)
        for k in keys:
            result = found.get(k)
            if isinstance(result, dict):
                result["results"] = list(result.get("results") or [])[:nb_results]
                return result
        return None

    def identify(self, paths, fps, project, nb_results=3, lang="zh", related_images=True) -> dict:
        """Identify one plant from up to 5 photos of the same individual (raw API answer)."""
        paths, fps = list(paths)[:MAX_IMAGES], list(fps)[:MAX_IMAGES]
        if not paths or len(paths) != len(fps):
            raise BadInput("Pl@ntNet 请求需要 1–5 张照片及其指纹")
        hit = self.cached(fps, project, nb_results, lang, related_images)
        if hit is not None:
            return hit

        key = self._key()
        params = request_params(nb_results, lang, related_images)
        try:
            files = [("images", (f"photo{i + 1}.jpg", jpeg_bytes(p), "image/jpeg")) for i, p in enumerate(paths)]
        except (OSError, ValueError, SyntaxError) as exc:   # unreadable / truncated photo
            raise PbiError("读取照片失败，无法上传到 Pl@ntNet", code="INTERNAL",
                           detail=f"{type(exc).__name__}: {exc}") from None
        data = [("organs", "auto") for _ in paths]
        url = f"{self.API}/identify/{quote(str(project), safe='')}"
        r = self._request("POST", url, key, params={**params, "api-key": key}, files=files, data=data,
                          timeout=IDENTIFY_TIMEOUT)
        if r.status_code == 400 and lang != "en" and "lang" in (r.text or ""):
            # language not offered for this project: ask again in English (cached under `lang`)
            r = self._request("POST", url, key, params={**params, "lang": "en", "api-key": key},
                              files=files, data=data, timeout=IDENTIFY_TIMEOUT)
        if r.status_code == 404:   # "Species not found": a valid answer, cache it
            result = {"results": [], "status": 404}
        else:
            self._check(r, key)
            result = self._json(r, key)
            if not isinstance(result, dict):
                raise Upstream("Pl@ntNet 返回了无法解析的内容", code="UPSTREAM", detail=str(type(result)))
            remaining = result.get("remainingIdentificationRequests")
            if remaining is not None:
                self.quota.plantnet_reported(remaining)
        result["_fps"] = fps
        self.kv.put(NS, cache_key(fps, project, nb_results, lang, related_images), result)
        return result

    # -- parsing --------------------------------------------------------------------------------
    @staticmethod
    def candidates(res) -> list[tuple[str, float, str, str]]:
        """[(scientificNameWithoutAuthor, score, family, common names joined by 、)]."""
        out = []
        for r in (res or {}).get("results", []) or []:
            sp = r.get("species") or {}
            out.append((sp.get("scientificNameWithoutAuthor", ""), float(r.get("score", 0.0) or 0.0),
                        (sp.get("family") or {}).get("scientificNameWithoutAuthor", ""),
                        "、".join((sp.get("commonNames") or [])[:2])))
        return out

    @staticmethod
    def related(res) -> dict[str, list[str]]:
        """{sci: up to 3 reference image URLs (small size)} from include-related-images."""
        out = {}
        for r in (res or {}).get("results", []) or []:
            sci = (r.get("species") or {}).get("scientificNameWithoutAuthor", "")
            urls = []
            for im in (r.get("images") or [])[:3]:
                u = (im.get("url") or {}) if isinstance(im, dict) else {}
                if u.get("s"):
                    urls.append(u["s"])
            if sci and urls:
                out[sci] = urls
        return out

    @staticmethod
    def common_names(res) -> dict[str, list[str]]:
        out = {}
        for r in (res or {}).get("results", []) or []:
            sp = r.get("species") or {}
            sci = sp.get("scientificNameWithoutAuthor", "")
            if sci:
                out[sci] = list(sp.get("commonNames") or [])
        return out
