"""Deterministic stand-ins for the network clients and the BioCLIP engine (SPEC 12, 13.1).

    from fakes import FakePlantNet, FakeBotAI, FakeEngine
    ctx = build_context(home=tmp, mode="headless", plantnet=FakePlantNet, botai=FakeBotAI, engine=FakeEngine)

All three construct without arguments (build_context instantiates override classes that way) and
implement the public members of PlantNetClient, BotAIClient and BioclipEngine (SPEC 5.3 / 5.4).
Answers depend only on the photo files / fingerprints, never on time or randomness:

* A photo whose file stem contains ``@Genus_epithet`` (e.g. ``IMG_0001@Ficus_hirta.jpg``, the
  same tag as tests/fake_worker.py) is that species: Pl@ntNet and Bot.CLIP rank it first, and the
  engine's embedding points at it in the fake ToL. Untagged photos get a species picked from the
  hash of their fingerprints (Pl@ntNet / Bot.CLIP) and a colour-based embedding (engine), so
  similar-looking pictures group together.
* Each fake records what it was asked (``calls``) and can be told to fail: Pl@ntNet after a number
  of identifications (PLANTNET_QUOTA), Bot.CLIP after its daily limit (BOTAI_DAILY_LIMIT), the
  engine for chosen files.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from florasort.errors import NoKey, PbiError, QuotaExhausted
from florasort.names.parse import parse_name
from florasort.sources.botai import CLIP_DAILY_LIMIT, average_clip
from florasort.sources.plantnet import MAX_IMAGES, PlantNetClient

NAME_TAG = re.compile(r"@([A-Z][a-z]+)_([a-z][a-z\-]+)")

# (scientific name, family, Chinese name, Chinese family name)
SPECIES = [
    ("Ficus hirta", "Moraceae", "粗叶榕", "桑科"),
    ("Ficus pumila", "Moraceae", "薜荔", "桑科"),
    ("Ficus variegata", "Moraceae", "杂色榕", "桑科"),
    ("Cymbidium ensifolium", "Orchidaceae", "建兰", "兰科"),
    ("Schefflera heptaphylla", "Araliaceae", "鹅掌柴", "五加科"),
    ("Melastoma malabathricum", "Melastomataceae", "野牡丹", "野牡丹科"),
    ("Melastoma dodecandrum", "Melastomataceae", "地菍", "野牡丹科"),
    ("Callerya reticulata", "Fabaceae", "网络鸡血藤", "豆科"),
    ("Rhodomyrtus tomentosa", "Myrtaceae", "桃金娘", "桃金娘科"),
    ("Psychotria asiatica", "Rubiaceae", "九节", "茜草科"),
    ("Mussaenda pubescens", "Rubiaceae", "玉叶金花", "茜草科"),
    ("Lygodium japonicum", "Lygodiaceae", "海金沙", "海金沙科"),
    ("Dicranopteris pedata", "Gleicheniaceae", "芒萁", "里白科"),
    ("Litsea cubeba", "Lauraceae", "山鸡椒", "樟科"),
    ("Cinnamomum camphora", "Lauraceae", "樟", "樟科"),
    ("Mallotus paniculatus", "Euphorbiaceae", "白楸", "大戟科"),
    ("Bidens pilosa", "Asteraceae", "鬼针草", "菊科"),
    ("Lantana camara", "Verbenaceae", "马缨丹", "马鞭草科"),
    ("Ilex asprella", "Aquifoliaceae", "秤星树", "冬青科"),
    ("Smilax china", "Smilacaceae", "菝葜", "菝葜科"),
]
_INFO = {s[0]: s for s in SPECIES}


def tag_species(path) -> str | None:
    """"Genus epithet" from an ``@Genus_epithet`` tag in the file stem, else None."""
    m = NAME_TAG.search(Path(str(path)).stem)
    return f"{m.group(1)} {m.group(2)}" if m else None


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:8], "little")


def _pick(text: str, n: int, exclude: Iterable[str] = ()) -> list[str]:
    """n distinct species from SPECIES chosen by a hash of `text`."""
    pool = [s[0] for s in SPECIES if s[0] not in set(exclude)]
    start = _seed(text) % len(pool)
    return [pool[(start + 7 * i) % len(pool)] for i in range(n)]


def _family(sci: str) -> str:
    return _INFO.get(sci, ("", "Fakeaceae"))[1]


def _cn(sci: str) -> str:
    return _INFO.get(sci, ("", "", ""))[2]


# =========================================================================================== Pl@ntNet
class FakePlantNet:
    """PlantNetClient look-alike. Answers are real API-shaped dicts, so the parsing helpers
    (`candidates`, `related`, `common_names`) are the real static methods.

    answers: {fp or file stem: [(sci, score), ...]}; [] means "Species not found" (404 answer).
    quota_left: identifications allowed before QuotaExhausted(PLANTNET_QUOTA) (None = unlimited);
        `refill()` sets it again (e.g. before a retry).
    fail: {fp: PbiError} raised when a request contains that photo.
    delay: seconds per identification (cancel tests).
    """

    API = PlantNetClient.API
    candidates = staticmethod(PlantNetClient.candidates)
    related = staticmethod(PlantNetClient.related)
    common_names = staticmethod(PlantNetClient.common_names)

    def __init__(self, answers: dict | None = None, *, configured: bool = True, quota_left: int | None = None,
                 fail: dict | None = None, delay: float = 0.0, top_score: float = 0.62, quota=None,
                 remaining: int = 500):
        self.answers = dict(answers or {})
        self._configured = configured
        self.quota_left = quota_left
        self.fail = dict(fail or {})
        self.delay = delay
        self.top_score = top_score
        self.quota = quota
        self.remaining = remaining
        self.calls: list[tuple[str, ...]] = []        # fps of every request that "reached the server"
        self._cache: dict[tuple, dict] = {}
        self._lock = threading.Lock()

    # -- key ------------------------------------------------------------------------------------
    def configured(self) -> bool:
        return self._configured

    def test_key(self, key: str | None = None) -> dict:
        if not (key or self._configured):
            raise NoKey("还没有设置 Pl@ntNet API Key（在“设置”页填写）")
        return {"ok": True, "message": "Key 有效",
                "projects": [{"id": "k-china", "title": "China"}, {"id": "all", "title": "World flora"}]}

    def refill(self, quota_left: int | None = None) -> None:
        with self._lock:
            self.quota_left = quota_left

    # -- answers --------------------------------------------------------------------------------
    def _species_for(self, paths, fps) -> list[tuple[str, float]]:
        for p, fp in zip(paths, fps):
            for key in (fp, Path(str(p)).stem):
                if key in self.answers:
                    return [(str(s), float(v)) for s, v in self.answers[key]]
        tagged = next((t for t in (tag_species(p) for p in paths) if t), None)
        if tagged:
            others = _pick(tagged, 2, exclude=[tagged])
            return [(tagged, self.top_score), (others[0], 0.1), (others[1], 0.04)]
        picked = _pick("pn:" + "|".join(sorted(fps)), 3)
        return list(zip(picked, (0.35, 0.2, 0.08)))

    def _answer(self, ranked, nb_results, related_images) -> dict:
        if not ranked:
            return {"results": [], "status": 404}
        results = []
        for sci, score in ranked[:nb_results]:
            genus = sci.split()[0]
            cn = _cn(sci)
            r = {"score": score,
                 "species": {"scientificNameWithoutAuthor": sci, "scientificNameAuthorship": "L.",
                             "scientificName": f"{sci} L.",
                             "genus": {"scientificNameWithoutAuthor": genus, "scientificName": genus},
                             "family": {"scientificNameWithoutAuthor": _family(sci), "scientificName": _family(sci)},
                             "commonNames": [cn, f"{genus} common"] if cn else [f"{genus} common"]},
                 "gbif": {"id": str(_seed(sci) % 10_000_000)}}
            if related_images:
                slug = sci.replace(" ", "_").lower()
                r["images"] = [{"organ": "leaf", "url": {"o": f"https://bs.plantnet.org/image/o/{slug}{i}",
                                                         "m": f"https://bs.plantnet.org/image/m/{slug}{i}",
                                                         "s": f"https://bs.plantnet.org/image/s/{slug}{i}"}}
                               for i in range(3)]
            results.append(r)
        return {"query": {"project": "fake", "organs": ["auto"]}, "language": "zh",
                "bestMatch": results[0]["species"]["scientificName"], "results": results,
                "remainingIdentificationRequests": self.remaining, "version": "fake"}

    def cached(self, fps, project: str, nb_results: int = 3, lang: str = "zh", related_images: bool = True) -> dict | None:
        key = (tuple(sorted(list(fps)[:MAX_IMAGES])), project)
        with self._lock:
            hit = self._cache.get(key)
        if hit is None:
            return None
        res = dict(hit)
        res["results"] = list(hit.get("results") or [])[:nb_results]
        return res

    def identify(self, paths, fps, project, nb_results=3, lang="zh", related_images=True) -> dict:
        paths, fps = list(paths)[:MAX_IMAGES], list(fps)[:MAX_IMAGES]
        hit = self.cached(fps, project, nb_results, lang, related_images)
        if hit is not None:
            return hit
        if not self._configured:
            raise NoKey("还没有设置 Pl@ntNet API Key（在“设置”页填写）")
        for fp in fps:
            if fp in self.fail:
                raise self.fail[fp]
        with self._lock:
            if self.quota_left is not None and self.quota_left <= 0:
                raise QuotaExhausted("Pl@ntNet 今日鉴定额度已用完", code="PLANTNET_QUOTA")
            if self.quota_left is not None:
                self.quota_left -= 1
            self.remaining = max(0, self.remaining - 1)
            self.calls.append(tuple(fps))
        if self.delay:
            time.sleep(self.delay)
        res = self._answer(self._species_for(paths, fps), max(nb_results, 5), related_images)
        res["_fps"] = fps
        with self._lock:
            self._cache[(tuple(sorted(fps)), project)] = res
        if self.quota is not None and "remainingIdentificationRequests" in res:
            self.quota.plantnet_reported(res["remainingIdentificationRequests"])
        out = dict(res)
        out["results"] = list(res.get("results") or [])[:nb_results]
        return out


# =========================================================================================== Baidu
class FakeBaidu:
    """BaiduClient look-alike: Chinese names with scores, one photo per call, cached by fp.

    answers: {fp or file stem: [(Chinese name, score) or (Chinese name, score, scientific name), ...]}; the
        third part goes into the encyclopedia text. Tagged photos: their species, by its name in SPECIES.
    left: calls allowed, then QuotaExhausted(BAIDU_QUOTA) (None = unlimited). fail: {fp: PbiError}.
    """

    def __init__(self, answers: dict | None = None, *, configured: bool = True, left: int | None = None, fail: dict | None = None,
                 top: float = 0.8, delay: float = 0.0):
        self.answers, self._configured, self.left, self.fail = dict(answers or {}), configured, left, dict(fail or {})
        self.top, self.delay = top, delay
        self.calls: list[str] = []
        self._cache: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def configured(self) -> bool:
        return self._configured

    def cached(self, fp: str) -> list[dict] | None:
        with self._lock:
            hit = self._cache.get(fp)
        return [dict(r) for r in hit] if hit is not None else None

    def _rows(self, path, fp) -> list[tuple]:
        for key in (fp, Path(str(path)).stem):
            if key in self.answers:
                return self.answers[key]
        tagged = tag_species(path)
        names = [(tagged, self.top)] if tagged else []
        names += list(zip(_pick("bd:" + (tagged or fp), 2, exclude=[tagged]), (0.1, 0.05)))
        return [(_cn(s) or s, p, s) for s, p in names]

    def photo(self, path, fp) -> list[dict]:
        hit = self.cached(fp)
        if hit is not None:
            return hit
        if not self._configured:
            raise NoKey("还没有设置百度的 key")
        if fp in self.fail:
            raise self.fail[fp]
        with self._lock:
            if self.left is not None and self.left <= 0:
                raise QuotaExhausted("百度的识别次数已用完（服务器回复：Open api total request limit reached）", code="BAIDU_QUOTA")
            if self.left is not None:
                self.left -= 1
            self.calls.append(fp)
        if self.delay:
            time.sleep(self.delay)
        out = [{"name": r[0], "score": r[1], "text": f"{r[0]}（学名：{r[2]} L.）是一种植物" if len(r) > 2 else ""} for r in self._rows(path, fp)]
        with self._lock:
            self._cache[fp] = out
        return [dict(r) for r in out]


class FakeLatin:
    """LatinNames look-alike without a network: the encyclopedia text, the names given, then `names`.
    offline: names Wikidata "could not be asked about"."""

    def __init__(self, names: dict | None = None, offline: Iterable[str] = ()):
        self.names, self.offline = dict(names or {}), set(offline)
        self.chinese_of: dict[str, str] = {}
        self.genera: dict[str, str] = {}
        self.asked: list[str] = []

    def fresh(self) -> None:
        pass

    def one_name(self, sci_of: dict) -> dict:
        return dict(sci_of)

    def wikidata(self, names: Iterable[str], timeout=None) -> tuple[dict, list]:
        return {n: [[True, self.genera[n]]] for n in names if n in self.genera}, []

    def chinese(self, names: Iterable[str], timeout=None) -> dict:
        return {n: self.chinese_of[n] for n in names if n in self.chinese_of}

    def lookup(self, texts: dict, own=(), timeout=None) -> tuple[dict, list]:
        out = {}
        for cn, text in texts.items():
            sci = (parse_name(text) or {}).get("species") or next((s for t in own for s in sorted(t.get(cn, ()))), "") or self.names.get(cn, "")
            if sci:
                out[cn] = sci
            else:
                self.asked.append(cn)
        return out, [cn for cn in texts if cn in self.offline and cn not in out]


# =========================================================================================== BotAI
class FakeBotAI:
    """BotAIClient look-alike: Bot.CLIP per photo (cached by fp, counted against a daily limit)
    and TaxonClean for the names in SPECIES (plus `taxon` extras).

    limit: Bot.CLIP calls allowed (then QuotaExhausted(BOTAI_DAILY_LIMIT)); `refill()` resets.
    answers: {fp or file stem: [(species, confidence), ...]} per photo.
    """

    BASE = "https://ai.plantplus.cn/api_tools"

    def __init__(self, answers: dict | None = None, *, configured: bool = True, limit: int = CLIP_DAILY_LIMIT,
                 taxon: dict | None = None, top_conf: float = 0.7, quota=None, delay: float = 0.0):
        self.answers = dict(answers or {})
        self._configured = configured
        self.limit = limit
        self.used = 0
        self.top_conf = top_conf
        self.quota = quota
        self.delay = delay
        self.taxon = dict(taxon or {})
        self.calls: list[str] = []             # fps sent to Bot.CLIP
        self.taxon_calls: list[list[str]] = []
        self._clip_cache: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def configured(self) -> bool:
        return self._configured

    def _need_key(self) -> None:
        if not self._configured:
            raise NoKey("还没有设置 BotAI API Key（在“设置”页填写）")

    def test_key(self, key: str | None = None) -> dict:
        if not key:
            self._need_key()
        row = self.taxon_match(["Ficus hirta"]).get("Ficus hirta", {})
        return {"ok": True, "message": "Key 有效",
                "sample": {"name": "Ficus hirta", "accepted_name": row.get("accepted_name", ""),
                           "common_name": row.get("common_name", "")}}

    def refill(self, limit: int = CLIP_DAILY_LIMIT) -> None:
        with self._lock:
            self.limit, self.used = limit, 0

    # -- Bot.CLIP -------------------------------------------------------------------------------
    def cached_clip(self, fp: str) -> list[dict] | None:
        with self._lock:
            hit = self._clip_cache.get(fp)
        return [dict(r) for r in hit] if hit is not None else None

    def clip_remaining(self) -> int:
        with self._lock:
            return max(0, self.limit - self.used)

    def _ranked(self, path, fp) -> list[tuple[str, float]]:
        for key in (fp, Path(str(path)).stem):
            if key in self.answers:
                return [(str(s), float(v)) for s, v in self.answers[key]]
        tagged = tag_species(path)
        if tagged:
            others = _pick("bc:" + tagged, 4, exclude=[tagged])
            return [(tagged, self.top_conf)] + list(zip(others, (0.12, 0.05, 0.03, 0.01)))
        picked = _pick("bc:" + fp, 5)
        return list(zip(picked, (0.3, 0.2, 0.1, 0.05, 0.02)))

    def clip_photo(self, path, fp) -> list[dict]:
        hit = self.cached_clip(fp)
        if hit is not None:
            return hit
        self._need_key()
        with self._lock:
            if self.used >= self.limit:
                if self.quota is not None:
                    self.quota.botclip_exhausted()
                raise QuotaExhausted(f"Bot.CLIP 今日 {CLIP_DAILY_LIMIT} 次额度已用完，明天再试",
                                     code="BOTAI_DAILY_LIMIT")
            self.used += 1
            self.calls.append(fp)
        if self.quota is not None:
            self.quota.botclip_add(1)
        if self.delay:
            time.sleep(self.delay)
        result = []
        for sci, conf in self._ranked(path, fp):
            genus = sci.split()[0]
            info = _INFO.get(sci)
            result.append({"species": sci, "zh_name": info[2] if info else "", "confidence": conf,
                           "family": _family(sci), "family_zh": info[3] if info else "",
                           "genus": genus, "genus_zh": ""})
        with self._lock:
            self._clip_cache[fp] = result
        return [dict(r) for r in result]

    def clip_group(self, paths, fps, k=5) -> tuple[list[tuple[str, float]], dict]:
        per_photo = [self.clip_photo(p, f) for p, f in zip(paths, fps)]
        return average_clip(per_photo, k)

    # -- TaxonClean -----------------------------------------------------------------------------
    def taxon_match(self, names: list[str], batch=200) -> dict[str, dict]:
        self._need_key()
        wanted = [n for n in dict.fromkeys(names) if isinstance(n, str) and n.strip()]
        with self._lock:
            self.taxon_calls.append(wanted)
        out = {}
        for n in wanted:
            if n in self.taxon:
                out[n] = {"拉丁名": n, **self.taxon[n]}
            elif n in _INFO:
                sci, fam, cn, fam_zh = _INFO[n]
                out[n] = {"拉丁名": n, "accepted_name": sci, "common_name": cn, "family": fam,
                          "family_zh": fam_zh, "taxonomicStatus": "accepted"}
        return out


# =========================================================================================== engine
class MemoryEmbedCache:
    """In-memory EmbedCache (same methods) for a FakeEngine without a cache directory."""

    def __init__(self, model_id: str, dim: int):
        self.model_id, self.dim = model_id, dim
        self._data: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def get_many(self, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        found = np.zeros(len(keys), dtype=bool)
        with self._lock:
            for i, k in enumerate(keys):
                v = self._data.get(str(k))
                if v is not None:
                    out[i], found[i] = v, True
        return out, found

    def known(self, keys: list[str]) -> set[str]:
        with self._lock:
            return {k for k in map(str, keys) if k in self._data}

    def put_many(self, keys: list[str], vecs: np.ndarray) -> None:
        vecs = np.asarray(vecs, dtype=np.float32).reshape(len(keys), -1)
        if vecs.shape[1] != self.dim:
            raise PbiError(f"特征维度与缓存不符（{vecs.shape[1]} ≠ {self.dim}）", code="MODEL_MISMATCH")
        with self._lock:
            for k, v in zip(keys, vecs):
                self._data[str(k)] = v.astype(np.float16).astype(np.float32)   # like the fp16 SQLite cache

    def count(self, prefix: str = "") -> int:
        with self._lock:
            return sum(1 for k in self._data if k.startswith(prefix))

    def delete_many(self, keys: list[str]) -> None:
        with self._lock:
            for k in keys:
                self._data.pop(str(k), None)

    def close(self) -> None:
        pass


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


def name_vector(name: str, dim: int) -> np.ndarray:
    """Deterministic unit vector of a name (same formula as tests/fake_worker.py)."""
    return _unit(np.random.default_rng(_seed("name:" + name)).standard_normal(dim))


class FakeEngine:
    """BioclipEngine look-alike (SPEC 5.4) without a worker.

    ToL = `names` (default: SPECIES), rows are name_vector(name). Image embeddings: a fixed random
    projection of the 4x4 RGB thumbnail plus a small content-hash part; a ``@Genus_epithet`` tag
    pulls the vector onto that name, so rank_tol returns it first.
    cache_dir: EmbedCache directory; "auto" = $PBI_HOME/cache when PBI_HOME is set, else memory.
    fail: file names (or stems) whose embedding fails (ok=False), like an unreadable photo.
    """

    def __init__(self, cache_dir="auto", *, model_id: str = "fake-bioclip", dim: int = 64,
                 names: list[str] | None = None, logit_scale: float = 100.0, available: bool = True,
                 reason: str = "", fail: Iterable[str] = (), delay: float = 0.0,
                 load_error: PbiError | None = None):
        self.model_id: str | None = model_id
        self.dim = int(dim)
        self.logit_scale = float(logit_scale)
        self._names = list(names) if names is not None else [s[0] for s in SPECIES]
        self._tol = np.stack([name_vector(n, self.dim) for n in self._names], axis=1)   # [D, N]
        self._pos: dict[str, int] = {}
        for i, n in enumerate(self._names):
            self._pos.setdefault(n, i)
        self._available, self._reason = available, reason
        self.fail = set(fail)
        self.delay = delay
        self.load_error = load_error
        if cache_dir == "auto":
            cache_dir = (Path(os.environ["PBI_HOME"]) / "cache") if os.environ.get("PBI_HOME") else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache = None
        self._state = "stopped"
        self.loads = 0
        self.idle_applied = 0                    # apply_idle() calls: "空闲卸载" was saved
        self.releases = 0                        # release() calls that found it loaded
        self.embedded: list[str] = []            # fps computed (cache misses)
        self.text_encoded: list[str] = []
        self._lock = threading.Lock()

    # -- lifecycle ------------------------------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        return (True, "") if self._available else (False, self._reason or "本地 BioCLIP 模型不可用（测试）")

    def apply_idle(self) -> None:
        self.idle_applied += 1

    def release(self) -> bool:
        was = self._state != "stopped"
        self._state = "stopped"
        self.releases += was
        return was

    def ensure_loaded(self, job=None) -> dict:
        ok, reason = self.available()
        if not ok:
            raise PbiError(reason, code="MODEL_NOT_INSTALLED")
        if self.load_error is not None:
            self._state = "error"
            raise self.load_error
        if self._state != "ready":
            self.loads += 1
            self._state = "ready"
        return {"model_id": self.model_id, "dim": self.dim, "logit_scale": self.logit_scale,
                "n_tol": len(self._names), "device": "cpu", "device_name": "Fake CPU", "load_s": 0.0}

    def status(self) -> dict:
        return {"worker": self._state, "model_id": self.model_id, "device": "cpu" if self._state == "ready" else None,
                "device_name": "Fake CPU" if self._state == "ready" else None, "error": ""}

    def unload(self) -> None:
        self._state = "stopped"

    def shutdown(self) -> None:
        self._state = "stopped"
        if self._cache is not None:
            try:
                self._cache.close()
            except Exception:
                pass

    # -- embeddings -----------------------------------------------------------------------------
    def emb_cache(self):
        with self._lock:
            if self._cache is None:
                if self.cache_dir is not None:
                    from florasort.cache import EmbedCache
                    self._cache = EmbedCache(self.cache_dir, self.model_id, self.dim)
                else:
                    self._cache = MemoryEmbedCache(self.model_id, self.dim)
            return self._cache

    def image_vector(self, path) -> np.ndarray:
        """Embedding of one photo file (raises for unreadable files)."""
        from florasort.imaging import load_image

        p = Path(str(path))
        if p.name in self.fail or p.stem in self.fail:
            raise OSError("cannot identify image file (simulated)")
        data = p.read_bytes()
        noise = _unit(np.random.default_rng(int.from_bytes(hashlib.sha1(data).digest()[:8], "little"))
                      .standard_normal(self.dim))
        small = np.asarray(load_image(p, max_side=64).resize((4, 4)), dtype=np.float32) / 255.0
        proj = np.random.default_rng(1234 + self.dim).standard_normal((48, self.dim)).astype(np.float32)
        v = _unit(_unit((small.reshape(-1) - 0.5) @ proj) + 0.15 * noise)
        tagged = tag_species(p)
        if tagged:
            v = _unit(0.9 * name_vector(tagged, self.dim) + 0.3 * v)
        return v

    def has_all(self, fps: list[str]) -> bool:
        return self.emb_cache().known(fps) >= set(fps)

    def embed(self, paths: list[str], fps: list[str], job=None) -> tuple[np.ndarray, np.ndarray]:
        """float32 [n, D] (zero rows where it failed) and the ok mask; cached by fp."""
        if not fps or not self.has_all(fps):         # as the real one: no worker for what is cached
            self.ensure_loaded(job)
        paths, fps = list(paths), list(fps)
        cache = self.emb_cache()
        emb, ok = cache.get_many(fps) if fps else (np.zeros((0, self.dim), np.float32), np.zeros(0, bool))
        emb = np.array(emb, dtype=np.float32).reshape(len(fps), self.dim)
        ok = np.array(ok, dtype=bool)
        todo = [i for i in range(len(fps)) if not ok[i]]
        done = len(fps) - len(todo)
        for start in range(0, len(todo), 64):
            if job is not None:
                job.check()
            chunk = todo[start:start + 64]
            keys, vecs = [], []
            for i in chunk:
                if self.delay:
                    time.sleep(self.delay)
                try:
                    v = self.image_vector(paths[i])
                except Exception:
                    continue
                emb[i], ok[i] = v, True
                keys.append(fps[i])
                vecs.append(v)
                self.embedded.append(fps[i])
            if keys:
                cache.put_many(keys, np.stack(vecs))
            done += len(chunk)
            if job is not None:
                job.progress(done)
        return emb, ok

    # -- ToL ------------------------------------------------------------------------------------
    def tol_names(self) -> list[str]:
        return list(self._names)

    def rank_tol(self, q: np.ndarray, k=3) -> tuple[list[list[tuple[str, float]]], np.ndarray]:
        q = np.asarray(q, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if q.shape[1] != self.dim:
            raise PbiError(f"查询向量维度 {q.shape[1]} 与模型维度 {self.dim} 不符", code="MODEL_MISMATCH")
        logits = self.logit_scale * (q.astype(np.float64) @ self._tol.astype(np.float64))
        mx = logits.max(axis=1, keepdims=True)
        log_z = (mx + np.log(np.exp(logits - mx).sum(axis=1, keepdims=True)))[:, 0]
        k = max(1, min(int(k), len(self._names)))
        idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
        out = [[(self._names[j], float(np.exp(logits[r, j] - log_z[r]))) for j in idx[r]] for r in range(len(q))]
        return out, log_z.astype(np.float32)

    def label_matrix(self, names: list[str], aliases: dict | None = None, job=None) -> tuple[np.ndarray, list[str]]:
        """[D, n] label embeddings: the ToL row of the name (or its alias), else a text embedding;
        returns the names that had to be text-encoded."""
        aliases = aliases or {}
        out = np.zeros((self.dim, len(names)), dtype=np.float32)
        encoded = []
        for j, n in enumerate(names):
            i = self._pos.get(n)
            if i is None and aliases.get(n):
                i = self._pos.get(aliases[n])
            if i is not None:
                out[:, j] = self._tol[:, i]
            else:
                out[:, j] = name_vector("txt:" + n, self.dim)
                encoded.append(n)
        with self._lock:
            self.text_encoded.extend(encoded)
        return out, encoded


# =========================================================================================== helpers
def make_jpeg(path, color=(80, 140, 60), *, taken: str | None = None, gps: tuple[float, float] | None = None,
              size=(96, 72), noise_seed: int | None = None) -> Path:
    """Write a small JPEG, optionally with EXIF DateTimeOriginal ("YYYY:MM:DD HH:MM:SS") and GPS."""
    from PIL import Image

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[...] = color
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        arr = np.clip(arr.astype(np.int16) + rng.integers(-12, 13, arr.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, "RGB")
    exif = Image.Exif()
    if taken:
        exif.get_ifd(0x8769)[36867] = taken
        exif[306] = taken
    if gps:
        lat, lon = gps

        def dms(v: float):
            v = abs(v)
            d = int(v)
            m = int((v - d) * 60)
            s = round(((v - d) * 60 - m) * 60, 4)
            return (float(d), float(m), float(s))

        exif.get_ifd(0x8825).update({1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lon >= 0 else "W", 4: dms(lon)})
    im.save(p, "JPEG", quality=90, exif=exif.tobytes() if (taken or gps) else b"")
    return p


__all__ = ["FakePlantNet", "FakeBotAI", "FakeEngine", "MemoryEmbedCache", "SPECIES", "NAME_TAG",
           "tag_species", "name_vector", "make_jpeg"]
