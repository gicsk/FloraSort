"""百度植物识别 (Baidu AI Cloud, image-classify/v1/plant) client, SPEC 5.3.

One photo per call, the best three Chinese names with scores; an encyclopedia text comes along that often
holds the scientific name (names.latin). Answers are cached per photo fingerprint (cache.sqlite, namespace
"baidu"), so a photo is never paid for twice. The user's own API Key and Secret Key; from them comes an
access token (30 days) that has to be part of the URL: no text with a URL may reach a message or the log.

Free are 10,000 calls once, not per day (personal account; failed calls count too), 2 calls per second.
So a photo is sent again only when the server says that it was too busy, never when its answer was lost on
the way. What is left is not in any answer: only our own calls are counted (quota.json). When the server
says a limit is reached, its words are quoted: it does not say until when.
Docs: https://cloud.baidu.com/doc/IMAGERECOGNITION/s/Mk3bcxe9i , error codes .../s/Lk3bcxeoc
"""
from __future__ import annotations

import base64
import hashlib
import logging
import math
import threading
import time

import requests

from .. import logs
from ..errors import NoKey, PbiError, QuotaExhausted, Upstream
from ..imaging import jpeg_bytes
from ..net import release
from . import redact

log = logging.getLogger(__name__)

NS = "baidu"
API_KEY, SECRET_KEY = KEY_NAMES = ("baidu_api_key", "baidu_secret_key")
BASE = "https://aip.baidubce.com"
SIDE = 1280
BAIKE = 5                       # encyclopedia texts for this many names (there are at most three)
TEXT_LEN = 300                  # of which the beginning is kept
MIN_INTERVAL = 0.55             # seconds between two calls
TRIES = 2                       # only for the errors in _AGAIN, and once more with a new token
TIMEOUT = (10, 60)              # the session repeats a connection that fails, but never a request that was sent
NOT_PLANT = "非植物"
NO_LATIN = "cn:"                # marks a Chinese name in a ranking of scientific names
# error_code of the answer (HTTP 200)
_AGAIN = {1, 2, 4, 18, 216401, 216630, 216634, 282000, 336000}      # "请再次请求": server busy, too fast
_TOKEN = {100, 110, 111}                        # the token is wrong or too old: a new one
_AUTH = {13, 14, 15} | _TOKEN
_USED_UP = {17, 19}
_PHOTO = {216200, 216201, 216202, 216203, 216205, 282100, 282102, 282107}       # empty, format, size, nothing in it, not allowed


class PhotoRefused(PbiError):
    """Baidu cannot do anything with this photo: asking again would only cost another call."""


def key_id(api_key: str) -> str:
    """Tells accounts apart in quota.json."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12] if api_key else ""


def _sent(exc: requests.RequestException) -> bool:
    """May the server have had the request (and counted it)? net.py notes it, except when there was no
    connection to try (an address or a proxy that cannot be used) or the answer broke off while it was read."""
    return getattr(exc, "pbi_sent", not isinstance(exc, (requests.ConnectTimeout, ValueError)))


def _score(row) -> float | None:
    try:
        value = float(row["score"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if 0 <= value <= 100 else None         # 0 to 1 so far; not NaN or infinite


class BaiduClient:
    def __init__(self, secrets, kv, quota, session_factory, *, sleep=time.sleep, clock=time.monotonic):
        self.secrets = secrets
        self.kv = kv
        self.quota = quota
        self._session_factory = session_factory
        self._sleep, self._clock = sleep, clock
        self._tokens: dict[tuple[str, str], tuple[str, float]] = {}     # key pair -> (token, good until)
        self._token_lock, self._pace_lock = threading.Lock(), threading.Lock()
        self._no_token: tuple[Upstream, float] | None = None            # the last failure to get one, and when
        self._last = -math.inf
        self._asking: set[str] = set()                  # photos under way
        self._answered = threading.Condition()

    # -- keys --------------------------------------------------------------------------------------------
    def configured(self) -> bool:
        return all(self.secrets.get(n) for n in KEY_NAMES)

    def _keys(self, api_key: str | None = None, secret_key: str | None = None) -> tuple[str, str]:
        pair = ((api_key or "").strip() or self.secrets.get(API_KEY), (secret_key or "").strip() or self.secrets.get(SECRET_KEY))
        if not all(pair):
            raise NoKey("百度植物识别要填 API Key 和 Secret Key 两个（在“设置”页填写）")
        return pair

    def _token(self, pair: tuple[str, str], renew: str | None = None) -> str:
        """The access token of a key pair; renew: the one that was refused."""
        since = self._clock()
        with self._token_lock:
            token, until = self._tokens.get(pair, ("", 0.0))
            if token and token != renew and self._clock() < until:
                return token
            if self._no_token and self._no_token[1] > since:    # it failed while this thread waited for the lock
                raise self._no_token[0]
            try:
                j = self._post("/oauth/2.0/token", pair, timeout=(10, 30), data={
                    "grant_type": "client_credentials", "client_id": pair[0], "client_secret": pair[1]})
            except Upstream as exc:
                self._no_token = (exc, self._clock())
                raise
            token = j.get("access_token")
            if not isinstance(token, str) or not token:
                why = str(j.get("error_description") or j.get("error") or "")
                which = "API Key" if "client id" in why.lower() else "Secret Key" if "authentication" in why.lower() else "API Key 或 Secret Key"
                raise Upstream(f"百度没有接受这个 {which}", code="BAIDU_AUTH", detail=redact(why[:200], *pair))
            logs.add_secret(token)
            life = j.get("expires_in")                      # 30 days
            self._tokens[pair] = (token, self._clock() + (max(60, life - 3600) if isinstance(life, (int, float)) else 86400))
            return token

    # -- HTTP --------------------------------------------------------------------------------------------
    def _post(self, path: str, pair: tuple[str, str], sent=lambda: None, **kw) -> dict:
        """The JSON object of one request; sent() is called when the server has had the request. An exception
        of requests names the URL, which holds the token: only its type is told."""
        s = self._session_factory()
        try:
            r = s.post(BASE + path, **kw)
            status, text = r.status_code, (r.text or "")[:200]
        except requests.RequestException as exc:
            if _sent(exc):
                sent()
            raise Upstream("无法连接百度，请检查网络或代理设置", code="NETWORK", detail=type(exc).__name__) from None
        finally:
            release(s)
        sent()
        try:
            j = r.json()
        except ValueError:
            j = None
        if not isinstance(j, dict):
            raise Upstream(f"百度返回了无法解析的内容（HTTP {status}）", code="UPSTREAM", detail=redact(text, *pair))
        return j

    def _pace(self) -> None:
        with self._pace_lock:
            wait = MIN_INTERVAL - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()

    def _plant(self, data: bytes, pair: tuple[str, str]) -> list[dict]:
        body = {"image": base64.b64encode(data).decode("ascii"), "baike_num": BAIKE}
        key = key_id(pair[0])
        refused = None                      # a token the server did not accept
        tries = 0
        while True:
            token = self._token(pair, refused)
            self._pace()
            j = self._post("/rest/2.0/image-classify/v1/plant", pair, sent=lambda: self.quota.baidu_add(1, key),
                           params={"access_token": token}, data=body, timeout=TIMEOUT)
            tries += 1
            try:
                code = int(j.get("error_code") or 0)
            except (TypeError, ValueError):
                code = -1
            if not code:
                rows = j.get("result")
                if not isinstance(rows, list):
                    raise Upstream("百度返回了无法识别的结果", code="UPSTREAM", detail=redact(str(j)[:200], token, *pair))
                self.quota.baidu_ok(key)
                return rows
            said = redact(" ".join(str(j.get("error_msg") or "").split())[:120], token, *pair)
            if code in _TOKEN and refused is None:
                refused = token
            elif code in _AGAIN and tries < TRIES:
                self._sleep(2)
            else:
                if code in _USED_UP:
                    self.quota.baidu_exhausted(key)
                raise self._error(code, said)

    def _error(self, code: int, said: str) -> PbiError:
        detail = f"error_code {code}: {said}"
        if code in _USED_UP:
            return QuotaExhausted(f"百度的识别次数已用完（服务器回复：{said or code}）", code="BAIDU_QUOTA", detail=detail)
        if code == 6:
            return Upstream("这个百度应用没有“植物识别”的权限，请在百度控制台的应用里勾选这个接口", code="BAIDU_AUTH", detail=detail)
        if code in _AUTH:
            return Upstream("百度没有接受这组 API Key 和 Secret Key", code="BAIDU_AUTH", detail=detail)
        if code in _PHOTO:
            return PhotoRefused(f"百度没有接受这张照片（{said or code}）", code="INTERNAL", detail=detail)
        return Upstream(f"百度返回错误（{said or code}）", code="UPSTREAM", detail=detail)

    def test_key(self, api_key: str | None = None, secret_key: str | None = None) -> dict:
        """Both keys, and with one real call (a small bundled picture) whether the plant interface is open to
        them: nothing else tells. Nothing is cached."""
        from ..paths import resource
        pair = self._keys(api_key, secret_key)
        self._plant(jpeg_bytes(resource("sample.jpg"), max_side=640, quality=85), pair)
        return {"ok": True, "message": "Key 有效，植物识别可用（测试用掉 1 次）"}

    # -- photos ------------------------------------------------------------------------------------------
    def cached(self, fp: str) -> list[dict] | None:
        hit = self.kv.get(NS, fp)
        if not isinstance(hit, list):
            return None
        rows = [r for r in hit if isinstance(r, dict) and isinstance(r.get("name"), str) and r["name"]
                and isinstance(r.get("text", ""), str) and _score(r) is not None]
        return rows if rows or not hit else None            # nothing usable (a record from elsewhere): not known

    def photo(self, path, fp: str) -> list[dict]:
        """[{"name": Chinese name, "score", "text": beginning of the encyclopedia text}], best first; [] for a
        photo Baidu refuses. A photo that is under way (a cancelled run goes on for a moment) is waited for
        instead of paid for twice."""
        with self._answered:
            while fp in self._asking:
                self._answered.wait()
            self._asking.add(fp)
        try:
            hit = self.cached(fp)
            return hit if hit is not None else self._ask(path, fp)
        finally:
            with self._answered:
                self._asking.discard(fp)
                self._answered.notify_all()

    def _ask(self, path, fp: str) -> list[dict]:
        pair = self._keys()
        try:
            data = jpeg_bytes(path, max_side=SIDE, quality=90)
        except (OSError, ValueError, SyntaxError) as exc:       # unreadable / truncated photo
            raise PbiError("读取照片失败，无法发送给百度", code="INTERNAL", detail=f"{type(exc).__name__}: {exc}") from None
        try:
            rows = self._plant(data, pair)
        except PhotoRefused as exc:
            log.warning("%s: %s", exc.message, exc.detail)
            rows = []
        out = []
        for r in rows:
            if isinstance(r, dict) and r.get("name") and _score(r) is not None:
                info = r.get("baike_info")
                text = str((info if isinstance(info, dict) else {}).get("description") or "")
                out.append({"name": str(r["name"]).strip()[:60], "score": round(_score(r), 5), "text": text[:TEXT_LEN]})
        self.kv.put(NS, fp, out)
        return out

    def drain(self, seconds: float) -> None:
        """Wait for the answers under way (they are paid for), at most this long: the program is closing."""
        with self._answered:
            self._answered.wait_for(lambda: not self._asking, timeout=max(0.0, seconds))


def average(per_photo: list[list[dict]], sci_of: dict[str, str]) -> tuple[list[tuple[str, float]], dict[str, str]]:
    """Group candidates from the answers of its photos: scores averaged (a name a photo does not list counts
    0 for it, "not a plant" 0 for every name; a photo that was refused is left out). Names of one species
    (sci_of: {Chinese name: scientific name}) count together; a name without a scientific one stays, as
    NO_LATIN + name. -> ([(name, score)] best first, {scientific name: its best Chinese name})."""
    total: dict[str, float] = {}
    parts: dict[str, dict[str, float]] = {}
    for rows in per_photo:
        for r in rows:
            cn = r["name"]
            if cn != NOT_PLANT:
                key = sci_of.get(cn) or NO_LATIN + cn
                total[key] = total.get(key, 0.0) + float(r["score"])
                of = parts.setdefault(key, {})
                of[cn] = of.get(cn, 0.0) + float(r["score"])
    n = max(sum(1 for rows in per_photo if rows), 1)
    ranked = sorted(((k, v / n) for k, v in total.items()), key=lambda x: -x[1])
    return ranked, {k: max(of, key=of.get) for k, of in parts.items() if not k.startswith(NO_LATIN)}

