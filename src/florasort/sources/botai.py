"""BotAI (植物科学数据中心, ai.plantplus.cn) client (port of plant-id botai.py), SPEC 5.3.

- Bot.CLIP-100K: one photo per call, 100 calls a day. Calls are counted locally in quota.json;
  when the counter has reached 100, QuotaExhausted with code BOTAI_DAILY_LIMIT is raised without
  calling. Answers are cached per photo fingerprint (cache.sqlite namespace "botclip").
- Bot.TaxonClean: batch name matching; answers cached per name ("taxonclean", the records only, as
  legacy taxonclean.json). Names TaxonClean does not know are remembered for 30 days in a namespace
  of their own ("taxonclean_miss", value: ISO date) so they are not asked again. It has a limit we
  know nothing about: on 2026-12-23 and 24 the first call of the day was refused with
  “处理文件数已达上限”.

The gateway answers HTTP 200 with success:false for refused calls. A refusal mentioning “上限” gets
the code BOTAI_LIMIT. The server says neither what is counted nor when it starts again, so the
message only quotes it: no “今日”, no promise for tomorrow.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, timedelta

import requests

from ..errors import NoKey, PbiError, QuotaExhausted, Upstream
from ..imaging import jpeg_bytes
from ..net import release
from . import redact

log = logging.getLogger(__name__)

NS_CLIP = "botclip"
NS_TAXON = "taxonclean"
NS_TAXON_MISS = "taxonclean_miss"  # names TaxonClean did not match -> ISO date of the answer
KEY_NAME = "botai_api_key"
CLIP_DAILY_LIMIT = 100
CLIP_SIDE = 1280
UNMATCHED_TTL_DAYS = 30
_AUTH_HINTS = ("key", "认证", "授权", "鉴权", "无效", "token", "权限", "登录")


def _refused(text: str, status: int, key: str) -> QuotaExhausted:
    """The server refused because of a limit: an error that says it in the server's own words."""
    said = text
    try:
        j = json.loads(text)
        if isinstance(j, dict):
            said = str(j.get("results") or j.get("message") or "")
    except ValueError:
        pass
    said = redact(" ".join(said.split()), key).rstrip("。.")
    if "上限" not in said or "<" in said or len(said) > 80:       # an error page, or nothing said
        said = "已达上限" if status == 200 else f"请求太多或已达上限（HTTP {status}）"
    return QuotaExhausted(f"BotAI 拒绝了请求：{said}", code="BOTAI_LIMIT", detail=redact(f"HTTP {status}: {text[:300]}", key))


def _is_number(v) -> bool:
    try:
        float(v)
    except (TypeError, ValueError):
        return False
    return not isinstance(v, bool)


def average_clip(per_photo: list[list[dict]], k: int = 5) -> tuple[list[tuple[str, float]], dict]:
    """Group candidates from per-photo Bot.CLIP answers: confidences averaged over the photos (a
    species a photo does not list counts 0 for it). Returns ([(species, score)], {species: info})."""
    total: dict[str, float] = {}
    info: dict[str, dict] = {}
    for result in per_photo:
        for r in result:
            total[r["species"]] = total.get(r["species"], 0.0) + float(r["confidence"])
            info.setdefault(r["species"], r)
    n = max(len(per_photo), 1)
    ranked = sorted(((s, v / n) for s, v in total.items()), key=lambda x: -x[1])[:k]
    return ranked, info


class BotAIClient:
    BASE = "https://ai.plantplus.cn/api_tools"

    def __init__(self, secrets, kv, quota, session_factory, *, sleep=time.sleep):
        self.secrets = secrets
        self.kv = kv
        self.quota = quota
        self._session_factory = session_factory
        self._sleep = sleep
        self._taxon_lock = threading.Lock()

    # -- key ------------------------------------------------------------------------------------
    def configured(self) -> bool:
        return bool(self.secrets.get(KEY_NAME))

    def _key(self, key: str | None = None) -> str:
        key = (key or "").strip() or self.secrets.get(KEY_NAME)
        if not key:
            raise NoKey("还没有设置 BotAI API Key（在“设置”页填写）")
        return key

    # -- HTTP -----------------------------------------------------------------------------------
    def _post(self, path: str, *, key: str | None = None, retries: int = 3, timeout: float = 180, **kwargs):
        """POST with retries on network / parse errors (as the old client did)."""
        key = self._key(key)
        url = f"{self.BASE}/{path}"
        for attempt in range(retries):
            s = self._session_factory()
            try:
                r = s.post(url, headers={"BotAI-API-Key": key}, timeout=timeout, **kwargs)
                text = (r.text or "")[:300]
                if r.status_code in (401, 403):
                    raise Upstream("BotAI API Key 无效或没有权限", code="BOTAI_AUTH",
                                   detail=redact(f"HTTP {r.status_code}: {text}", key))
                if r.status_code == 429 or (r.status_code >= 400 and "上限" in text):
                    raise _refused(r.text or "", r.status_code, key)
                if 400 <= r.status_code < 500:   # a client error will not get better by retrying
                    raise Upstream(f"BotAI 返回错误（HTTP {r.status_code}）", code="UPSTREAM",
                                   detail=redact(f"HTTP {r.status_code}: {text}", key))
                r.raise_for_status()
                j = r.json()
                if isinstance(j, dict) and j.get("success") is False:
                    detail = str(j.get("results") or j.get("message") or j)
                    if "上限" in detail:
                        raise _refused(detail, r.status_code, key)
                    auth = any(h in detail.lower() for h in _AUTH_HINTS)
                    raise Upstream("BotAI API Key 无效或没有权限" if auth else "BotAI 拒绝了请求",
                                   code="BOTAI_AUTH" if auth else "UPSTREAM", detail=redact(detail[:300], key))
                return j
            except (requests.RequestException, ValueError) as exc:
                if attempt == retries - 1:
                    network = isinstance(exc, (requests.ConnectionError, requests.Timeout))
                    raise Upstream("无法连接 BotAI，请检查网络或代理设置" if network else "BotAI 返回错误",
                                   code="NETWORK" if network else "UPSTREAM",
                                   detail=redact(f"{type(exc).__name__}: {exc}", key)[:500]) from None
                log.info("BotAI %s failed (attempt %d): %s", path, attempt + 1, redact(exc, key))
                self._sleep(3 * (attempt + 1))
            finally:
                release(s)      # a shared session stays open: the next call reuses the connection
        raise AssertionError("unreachable")  # pragma: no cover

    def test_key(self, key: str | None = None) -> dict:
        """TaxonClean on ["Ficus hirta"] (nothing cached). Costs no Bot.CLIP call, and says nothing about Bot.CLIP."""
        try:
            j = self._post("match_species_names/match/text", key=key, retries=1, timeout=60,
                           json={"names": ["Ficus hirta"]})
        except QuotaExhausted as exc:
            raise QuotaExhausted(f"{exc.message}。服务器没有说明何时恢复。这里测的是 TaxonClean（补中文名），没有测 Bot.CLIP",
                                 code=exc.code, detail=exc.detail) from None
        rows = (j.get("data") if isinstance(j, dict) else None) or []
        row = rows[0] if rows and isinstance(rows[0], dict) else {}
        return {"ok": True, "message": "Key 有效",
                "sample": {"name": "Ficus hirta", "accepted_name": row.get("accepted_name", ""),
                           "common_name": row.get("common_name", "")}}

    # -- Bot.CLIP-100K ---------------------------------------------------------------------------
    def cached_clip(self, fp: str) -> list[dict] | None:
        hit = self.kv.get(NS_CLIP, fp)
        return hit if isinstance(hit, list) else None

    def clip_remaining(self) -> int:
        return self.quota.botclip_remaining(CLIP_DAILY_LIMIT)

    def clip_photo(self, path, fp) -> list[dict]:
        """Top-5 of one photo: [{species, zh_name, confidence, family, family_zh, genus, genus_zh, ...}]."""
        hit = self.cached_clip(fp)
        if hit is not None:
            return hit
        if self.quota.botclip_refused():
            raise QuotaExhausted("BotAI 已达上限（服务器拒绝过请求），今天不再重试", code="BOTAI_LIMIT")
        if self.clip_remaining() <= 0:
            raise QuotaExhausted(f"Bot.CLIP 今日 {CLIP_DAILY_LIMIT} 次额度已用完，明天再试",
                                 code="BOTAI_DAILY_LIMIT")
        try:
            data = jpeg_bytes(path, max_side=CLIP_SIDE, quality=90)
        except (OSError, ValueError, SyntaxError) as exc:   # unreadable / truncated photo
            raise PbiError("读取照片失败，无法发送给 Bot.CLIP", code="INTERNAL",
                           detail=f"{type(exc).__name__}: {exc}") from None
        try:
            j = self._post("bot_clip/predict_file", files={"file": ("photo.jpg", data, "image/jpeg")})
        except QuotaExhausted:              # refused: not asked again until the date changes
            self.quota.botclip_exhausted()
            raise
        self.quota.botclip_add(1)
        result = j.get("result") if isinstance(j, dict) else None
        if not isinstance(result, list):
            raise Upstream("Bot.CLIP 返回了无法识别的结果", code="UPSTREAM", detail=redact(str(j)[:200]))
        result = [r for r in result if isinstance(r, dict) and r.get("species") and _is_number(r.get("confidence"))]
        for r in result:
            if str(r.get("zh_name")).lower() == "nan":  # species without a Chinese name
                r["zh_name"] = ""
        self.kv.put(NS_CLIP, fp, result)
        return result

    def clip_group(self, paths, fps, k=5) -> tuple[list[tuple[str, float]], dict]:
        """Candidates for a group of photos of one plant (confidences averaged over the photos)."""
        per_photo = [self.clip_photo(p, f) for p, f in zip(paths, fps)]
        return average_clip(per_photo, k)

    # -- Bot.TaxonClean --------------------------------------------------------------------------
    @staticmethod
    def _recent_miss(value) -> bool:
        """A "taxonclean_miss" entry that is still fresh (TaxonClean said no less than 30 days ago)."""
        try:
            when = date.fromisoformat(str(value)[:10])
        except ValueError:
            return False
        return date.today() - when <= timedelta(days=UNMATCHED_TTL_DAYS)

    def taxon_match(self, names: list[str], batch=200) -> dict[str, dict]:
        """{name: TaxonClean record} for the names TaxonClean knows. Record fields used by the app:
        accepted_name, common_name, family, family_zh, taxonomicStatus (plus 拉丁名 = the input)."""
        wanted = [n for n in dict.fromkeys(names) if isinstance(n, str) and n.strip()]
        with self._taxon_lock:
            cache = {n: v for n, v in self.kv.get_many(NS_TAXON, wanted).items() if isinstance(v, dict)}
            misses = {n for n, v in self.kv.get_many(NS_TAXON_MISS, [n for n in wanted if n not in cache]).items()
                      if self._recent_miss(v)}
            todo = [n for n in wanted if n not in cache and n not in misses]     # the caller's order: most
            # important first, because the service may refuse a later batch ("上限")
            for start in range(0, len(todo), batch):
                chunk = todo[start:start + batch]
                j = self._post("match_species_names/match/text", json={"names": chunk}, timeout=600)
                rows = (j.get("data") if isinstance(j, dict) else None) or []
                by_name = {r.get("拉丁名"): r for r in rows if isinstance(r, dict)}
                found = {n: {k: v for k, v in by_name[n].items() if k != "row_index"} for n in chunk if n in by_name}
                if found:
                    self.kv.put_many(NS_TAXON, found)
                    cache.update(found)
                today = date.today().isoformat()
                missed = {n: today for n in chunk if n not in found}
                if missed:
                    self.kv.put_many(NS_TAXON_MISS, missed)
        return {n: cache[n] for n in wanted if n in cache}
