"""sources/plantnet.py and sources/botai.py against a scripted HTTP session (no network), plus
`network`-marked checks against the real services (skipped without keys)."""
from __future__ import annotations

import hashlib
import io
import json
import os
from datetime import date, timedelta

import pytest
import requests
from PIL import Image

from fakes import make_jpeg
from florasort.cache import KvCache
from florasort.errors import BadInput, NoKey, PbiError, QuotaExhausted, Upstream
from florasort.quota import Quota
from florasort.sources import botai as botai_mod
from florasort.sources import plantnet as plantnet_mod
from florasort.sources.botai import BotAIClient, average_clip
from florasort.sources.plantnet import PlantNetClient, cache_key

PN_KEY = "2b10FAKEplantnetKEY0123456789"
BA_KEY = "botai-FAKE-key-abcdef123456"


class Secrets:
    def __init__(self, **values):
        self.values = values

    def get(self, name):
        return self.values.get(name, "")


def response(status=200, body=None, text=None) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r._content = (json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None
                  else (text or "").encode("utf-8"))
    r.encoding = "utf-8"
    r.url = "https://example.invalid/"
    return r


class Session:
    """Records requests; answers with handler(method, url, kwargs) -> Response | Exception."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, str, dict]] = []

    def factory(self):
        return self

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        out = self.handler(method, url, kw)
        if isinstance(out, Exception):
            raise out
        return out

    def post(self, url, **kw):
        return self.request("POST", url, **kw)

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def close(self):
        pass


def pn_answer(names=("Ficus hirta", "Ficus pumila", "Ficus variegata", "Ficus esquiroliana", "Ficus fistulosa"),
              remaining=461, images=True):
    results = []
    for i, n in enumerate(names):
        r = {"score": round(0.6 / (i + 1), 4),
             "species": {"scientificNameWithoutAuthor": n, "family": {"scientificNameWithoutAuthor": "Moraceae"},
                         "commonNames": ["粗叶榕", "五指毛桃", "hairy fig"] if i == 0 else [f"{n} common"]}}
        if images:
            r["images"] = [{"url": {"o": f"https://bs.plantnet.org/image/o/{i}{j}",
                                    "s": f"https://bs.plantnet.org/image/s/{i}{j}"}} for j in range(4)]
        results.append(r)
    return {"results": results, "remainingIdentificationRequests": remaining}


@pytest.fixture
def env(tmp_path):
    kv = KvCache(tmp_path / "cache.sqlite")
    quota = Quota(tmp_path / "quota.json")
    photos = [make_jpeg(tmp_path / f"IMG_{i}.jpg", (40 * i, 120, 60), taken="2021:08:30 10:00:0%d" % i,
                        gps=(22.31, 111.6)) for i in range(3)]
    yield kv, quota, [str(p) for p in photos]
    kv.close()


def fps_of(paths):
    from florasort.imaging import fingerprint
    return [fingerprint(p) for p in paths]


# ====================================================================================== Pl@ntNet
def test_cache_key_is_the_spec_formula():
    fps = ["b" * 20, "a" * 20]
    params = {"nb-results": 3, "lang": "zh", "include-related-images": "true"}
    expected = hashlib.sha1(json.dumps([sorted(fps), "k-china", params]).encode()).hexdigest()
    assert cache_key(fps, "k-china", 3, "zh", True) == expected


def test_identify_uploads_clean_jpegs_and_caches(env):
    kv, quota, paths = env
    sess = Session(lambda m, u, kw: response(200, pn_answer(names=("Ficus hirta", "Ficus pumila", "Ficus variegata"))))
    client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, sess.factory)
    assert client.configured()
    fps = fps_of(paths)
    res = client.identify(paths[:2], fps[:2], "k-china", nb_results=3)
    assert [c[0] for c in PlantNetClient.candidates(res)] == ["Ficus hirta", "Ficus pumila", "Ficus variegata"]
    assert quota.plantnet_remaining() == 461
    method, url, kw = sess.calls[0]
    assert method == "POST" and url == "https://my-api.plantnet.org/v2/identify/k-china"
    assert kw["params"] == {"nb-results": 3, "lang": "zh", "include-related-images": "true", "api-key": PN_KEY}
    assert [d for d in kw["data"]] == [("organs", "auto"), ("organs", "auto")]
    for field, (fname, data, ctype) in kw["files"]:
        assert field == "images" and ctype == "image/jpeg" and not fname.startswith("IMG_")
        with Image.open(io.BytesIO(data)) as im:
            assert not dict(im.getexif())                          # no EXIF / GPS uploaded
    # same photos again, even listed in another order or after a move: no request
    assert client.identify(list(reversed(paths[:2])), list(reversed(fps[:2])), "k-china") == res
    assert len(sess.calls) == 1
    assert kv.get("plantnet", cache_key(fps[:2], "k-china", 3, "zh", True))["_fps"] == fps[:2]


def test_identify_reuses_larger_cached_answers(env):
    kv, quota, paths = env
    fps = fps_of(paths)
    kv.put("plantnet", cache_key(fps[:1], "all", 10, "zh", True), pn_answer())
    sess = Session(lambda m, u, kw: pytest.fail("no request expected"))
    client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, sess.factory)
    res = client.identify(paths[:1], fps[:1], "all", nb_results=3, related_images=False)
    assert len(res["results"]) == 3
    assert client.cached(fps[:1], "all", 5, "zh", True)["results"][4]["species"]["scientificNameWithoutAuthor"] \
        == "Ficus fistulosa"
    assert client.cached(fps[:1], "all", 20, "zh", True) is None
    assert client.cached(fps[:1], "k-china", 3, "zh", True) is None


def test_related_and_common_names():
    res = pn_answer()
    rel = PlantNetClient.related(res)
    assert rel["Ficus hirta"] == [f"https://bs.plantnet.org/image/s/0{j}" for j in range(3)]
    assert PlantNetClient.common_names(res)["Ficus hirta"][:2] == ["粗叶榕", "五指毛桃"]
    sci, score, family, common = PlantNetClient.candidates(res)[0]
    assert (sci, family, common) == ("Ficus hirta", "Moraceae", "粗叶榕、五指毛桃")
    assert PlantNetClient.candidates({"results": [], "status": 404}) == []
    assert PlantNetClient.related(None) == {} and PlantNetClient.candidates(None) == []


def test_species_not_found_is_cached(env):
    kv, quota, paths = env
    sess = Session(lambda m, u, kw: response(404, {"statusCode": 404, "message": "Species not found"}))
    client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, sess.factory)
    fps = fps_of(paths)
    res = client.identify(paths[:1], fps[:1], "k-china")
    assert res["results"] == [] and res["status"] == 404
    client.identify(paths[:1], fps[:1], "k-china")
    assert len(sess.calls) == 1


def test_quota_auth_network_errors_redact_the_key(env):
    kv, quota, paths = env
    fps = fps_of(paths)
    cases = [
        (response(429, text=f"Too Many Requests api-key={PN_KEY}"), QuotaExhausted, "PLANTNET_QUOTA"),
        (response(401, text="Unauthorized"), Upstream, "PLANTNET_AUTH"),
        (response(403, text="Forbidden"), Upstream, "PLANTNET_AUTH"),
        (response(500, text="boom"), Upstream, "UPSTREAM"),
        (requests.ConnectionError(f"HTTPSConnectionPool: /v2/identify/k-china?api-key={PN_KEY}"), Upstream, "NETWORK"),
        (response(200, text="<html>"), Upstream, "UPSTREAM"),
    ]
    for out, exc_type, code in cases:
        client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, Session(lambda m, u, kw: out).factory)
        with pytest.raises(exc_type) as ei:
            client.identify(paths[:1], fps[:1], "k-china")
        assert ei.value.code == code
        assert PN_KEY not in ei.value.message and PN_KEY not in ei.value.detail
        assert kv.get("plantnet", cache_key(fps[:1], "k-china", 3, "zh", True)) is None   # errors not cached
    assert quota.plantnet_remaining() == 0          # the 429 told us so


def test_language_fallback(env):
    kv, quota, paths = env
    seen = []

    def handler(m, u, kw):
        seen.append(kw["params"]["lang"])
        if kw["params"]["lang"] != "en":
            return response(400, text='{"message":"\\"lang\\" must be one of [en, fr]"}')
        return response(200, pn_answer())

    client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, Session(handler).factory)
    fps = fps_of(paths)
    client.identify(paths[:1], fps[:1], "k-world-flora", lang="zh")
    assert seen == ["zh", "en"]
    assert client.cached(fps[:1], "k-world-flora", 3, "zh", True) is not None


def test_no_key_and_bad_input(env):
    kv, quota, paths = env
    client = PlantNetClient(Secrets(), kv, quota, Session(lambda *a: pytest.fail("no request")).factory)
    assert not client.configured()
    with pytest.raises(NoKey):
        client.identify(paths[:1], fps_of(paths[:1]), "k-china")
    with pytest.raises(BadInput):
        client.identify([], [], "k-china")


def test_at_most_five_photos(env, tmp_path):
    kv, quota, _ = env
    paths = [str(make_jpeg(tmp_path / f"x{i}.jpg", (10 * i, 50, 50))) for i in range(7)]
    sess = Session(lambda m, u, kw: response(200, pn_answer()))
    client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, sess.factory)
    client.identify(paths, fps_of(paths), "k-china")
    assert len(sess.calls[0][2]["files"]) == 5


def test_test_key(env):
    kv, quota, _ = env
    body = [{"id": "k-china", "title": "China", "speciesCount": 100}, {"id": "all", "title": "World"}]
    sess = Session(lambda m, u, kw: response(200, body))
    client = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, sess.factory)
    out = client.test_key()
    assert out["ok"] is True and out["projects"][0] == {"id": "k-china", "title": "China"}
    method, url, kw = sess.calls[0]
    assert method == "GET" and url.endswith("/v2/projects") and kw["params"] == {"api-key": PN_KEY}
    client.test_key("  other-key  ")
    assert sess.calls[1][2]["params"] == {"api-key": "other-key"}
    bad = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota,
                         Session(lambda m, u, kw: response(401, text="no")).factory)
    with pytest.raises(Upstream) as ei:
        bad.test_key()
    assert ei.value.code == "PLANTNET_AUTH"


# ====================================================================================== BotAI
def clip_body(top="Ficus hirta", conf=0.8, zh="粗叶榕"):
    return {"success": True, "result": [
        {"species": top, "zh_name": zh, "confidence": conf, "family": "Moraceae", "family_zh": "桑科",
         "genus": "Ficus", "genus_zh": "榕属"},
        {"species": "Ficus pumila", "zh_name": "nan", "confidence": 0.1, "family": "Moraceae", "family_zh": "桑科",
         "genus": "Ficus", "genus_zh": "榕属"}]}


def test_clip_photo_posts_file_counts_and_caches(env):
    kv, quota, paths = env
    sess = Session(lambda m, u, kw: response(200, clip_body()))
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, sess.factory, sleep=lambda s: None)
    fp = fps_of(paths[:1])[0]
    out = client.clip_photo(paths[0], fp)
    assert out[0]["species"] == "Ficus hirta" and out[1]["zh_name"] == ""
    method, url, kw = sess.calls[0]
    assert url == "https://ai.plantplus.cn/api_tools/bot_clip/predict_file"
    assert kw["headers"] == {"BotAI-API-Key": BA_KEY}
    fname, data, ctype = kw["files"]["file"]
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "JPEG" and not dict(im.getexif())
    assert quota.botclip_used() == 1
    assert client.clip_photo(paths[0], fp) == out
    assert len(sess.calls) == 1 and quota.botclip_used() == 1


def test_clip_photo_drops_malformed_rows_and_reports_unreadable_photos(env, tmp_path):
    kv, quota, paths = env
    body = clip_body()
    body["result"] += [{"species": "", "confidence": 0.3}, {"species": "Ficus nope", "confidence": None}, "junk"]
    sess = Session(lambda m, u, kw: response(200, body))
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, sess.factory, sleep=lambda s: None)
    out = client.clip_photo(paths[0], fps_of(paths[:1])[0])
    assert [r["species"] for r in out] == ["Ficus hirta", "Ficus pumila"]
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"\xff\xd8 not really a jpeg")
    with pytest.raises(PbiError) as ei:
        client.clip_photo(str(bad), "f" * 20)
    assert "读取照片失败" in ei.value.message and len(sess.calls) == 1
    pn = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, sess.factory)
    with pytest.raises(PbiError) as ei:
        pn.identify([str(bad)], ["f" * 20], "k-china")
    assert "读取照片失败" in ei.value.message and len(sess.calls) == 1


def test_clip_group_averages(env):
    kv, quota, paths = env
    answers = iter([clip_body("Ficus hirta", 0.8), clip_body("Ficus variegata", 0.6, "杂色榕")])
    sess = Session(lambda m, u, kw: response(200, next(answers)))
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, sess.factory, sleep=lambda s: None)
    ranked, info = client.clip_group(paths[:2], fps_of(paths[:2]))
    # a species a photo does not list counts 0 for that photo
    assert ranked == [("Ficus hirta", pytest.approx(0.4)), ("Ficus variegata", pytest.approx(0.3)),
                      ("Ficus pumila", pytest.approx(0.1))]
    assert info["Ficus hirta"]["zh_name"] == "粗叶榕" and info["Ficus pumila"]["zh_name"] == ""
    assert client.clip_group(paths[:2], fps_of(paths[:2]), k=1)[0] == [("Ficus hirta", pytest.approx(0.4))]
    assert len(sess.calls) == 2
    assert average_clip([], 5) == ([], {})


def test_daily_limit_local_and_remote(env, tmp_path):
    kv, quota, paths = env
    fps = fps_of(paths)
    quota.botclip_add(100)
    sess = Session(lambda m, u, kw: pytest.fail("no request when the local counter says 100"))
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, sess.factory, sleep=lambda s: None)
    with pytest.raises(QuotaExhausted) as ei:
        client.clip_photo(paths[0], fps[0])
    assert ei.value.code == "BOTAI_DAILY_LIMIT"

    kv2_quota = Quota(tmp_path / "quota2.json")
    refused = Session(lambda m, u, kw: response(200, {"success": False, "results": "处理文件数已达上限"}))
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, kv2_quota, refused.factory, sleep=lambda s: None)
    with pytest.raises(QuotaExhausted) as ei:
        client.clip_photo(paths[1], fps[1])
    assert ei.value.code == "BOTAI_LIMIT" and ei.value.message == "BotAI 拒绝了请求：处理文件数已达上限"
    assert kv2_quota.botclip_remaining() == 0 and len(refused.calls) == 1
    with pytest.raises(QuotaExhausted) as ei:               # left alone for the day, but it is not "100 used up"
        client.clip_photo(paths[1], fps[1])
    assert ei.value.code == "BOTAI_LIMIT" and "100" not in ei.value.message and len(refused.calls) == 1


@pytest.mark.parametrize("answer, said", [
    (response(200, {"success": False, "message": "处理文件数已达上限。"}), "处理文件数已达上限"),
    (response(403, {"success": False, "results": "处理文件数已达上限"}), None),            # 401 / 403: about the key
    (response(429, {"message": "本月次数已达上限"}), "本月次数已达上限"),
    (response(429, text="<html>Too Many Requests</html>"), "请求太多或已达上限（HTTP 429）"),
    (response(400, {"message": "处理文件数已达上限"}), "处理文件数已达上限")])
def test_a_refusal_is_quoted_not_explained(env, answer, said):
    """The server says neither what it counts nor until when: the app must not add “今日” or “明天”."""
    kv, quota, _paths = env
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, Session(lambda m, u, kw: answer).factory, sleep=lambda s: None)
    with pytest.raises(PbiError) as ei:
        client.test_key()
    if said is None:
        assert ei.value.code == "BOTAI_AUTH"
        return
    m = ei.value.message
    assert ei.value.code == "BOTAI_LIMIT" and m.startswith(f"BotAI 拒绝了请求：{said}。") and "没有测 Bot.CLIP" in m
    assert "今日" not in m and "明天" not in m and BA_KEY not in m + ei.value.detail
    assert quota.botclip_remaining() == 100                 # the test asked TaxonClean: Bot.CLIP stays usable


def test_botai_auth_and_network_errors(env):
    kv, quota, paths = env
    fps = fps_of(paths)
    for out, code in ((response(200, {"success": False, "message": "API Key 无效"}), "BOTAI_AUTH"),
                      (response(401, text="unauthorized"), "BOTAI_AUTH"),
                      (response(200, {"success": False, "message": "服务繁忙"}), "UPSTREAM"),
                      (requests.ConnectionError(f"BotAI-API-Key: {BA_KEY}"), "NETWORK")):
        sess = Session(lambda m, u, kw: out)
        client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, sess.factory, sleep=lambda s: None)
        with pytest.raises(Upstream) as ei:
            client.clip_photo(paths[0], fps[0])
        assert ei.value.code == code
        assert BA_KEY not in ei.value.detail and BA_KEY not in ei.value.message
    with pytest.raises(NoKey):
        BotAIClient(Secrets(), kv, quota, Session(lambda *a: None).factory).clip_photo(paths[0], fps[0])


def test_network_errors_are_retried(env):
    kv, quota, paths = env
    outs = iter([requests.Timeout("slow"), response(200, clip_body())])
    sleeps = []
    sess = Session(lambda m, u, kw: next(outs))
    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, sess.factory, sleep=sleeps.append)
    assert client.clip_photo(paths[0], fps_of(paths[:1])[0])[0]["species"] == "Ficus hirta"
    assert len(sess.calls) == 2 and sleeps == [3]


def test_taxon_match_batches_and_caches(env):
    kv, quota, _ = env
    batches = []

    def handler(m, u, kw):
        names = kw["json"]["names"]
        batches.append(names)
        rows = [{"拉丁名": n, "row_index": i, "accepted_name": n.replace("Callerya", "Wisteriopsis"),
                 "common_name": "网络鸡血藤" if "reticulata" in n else "粗叶榕", "family": "Fabaceae",
                 "family_zh": "豆科", "taxonomicStatus": "synonym"} for i, n in enumerate(names) if n != "Nonsense name"]
        return response(200, {"success": True, "data": rows})

    client = BotAIClient(Secrets(botai_api_key=BA_KEY), kv, quota, Session(handler).factory, sleep=lambda s: None)
    names = ["Callerya reticulata", "Ficus hirta", "Nonsense name", "Ficus hirta", ""]
    out = client.taxon_match(names, batch=2)
    assert set(out) == {"Callerya reticulata", "Ficus hirta"}
    assert out["Callerya reticulata"]["accepted_name"] == "Wisteriopsis reticulata"
    assert "row_index" not in out["Ficus hirta"]
    assert batches == [["Callerya reticulata", "Ficus hirta"], ["Nonsense name"]]
    assert client.taxon_match(names) == out
    assert len(batches) == 2                        # everything cached, unmatched names too
    # the "taxonclean" namespace holds TaxonClean records only (B's resolver reads it directly)
    assert kv.get("taxonclean", "Nonsense name") is None
    assert kv.get("taxonclean_miss", "Nonsense name") == date.today().isoformat()
    assert kv.count("taxonclean") == 2
    # unmatched names are asked again after the TTL
    stale = (date.today() - timedelta(days=botai_mod.UNMATCHED_TTL_DAYS + 1)).isoformat()
    kv.put("taxonclean_miss", "Nonsense name", stale)
    assert client.taxon_match(["Nonsense name"]) == {}
    assert batches[-1] == ["Nonsense name"]
    # a record cached by someone else (legacy import, resolver) is used as is
    kv.put("taxonclean", "Litsea cubeba", {"拉丁名": "Litsea cubeba", "common_name": "山鸡椒"})
    assert client.taxon_match(["Litsea cubeba"])["Litsea cubeba"]["common_name"] == "山鸡椒"
    assert batches[-1] == ["Nonsense name"]


def test_botai_test_key(env):
    kv, quota, _ = env
    sess = Session(lambda m, u, kw: response(200, {"success": True, "data": [
        {"拉丁名": "Ficus hirta", "accepted_name": "Ficus hirta", "common_name": "粗叶榕"}]}))
    client = BotAIClient(Secrets(), kv, quota, sess.factory, sleep=lambda s: None)
    out = client.test_key("typed-key-1234")
    assert out["ok"] is True and out["sample"]["common_name"] == "粗叶榕"
    assert sess.calls[0][2]["headers"] == {"BotAI-API-Key": "typed-key-1234"}
    assert kv.count("taxonclean") == 0              # testing a key caches nothing


def test_plantnet_module_constants():
    assert plantnet_mod.MAX_IMAGES == 5
    assert PlantNetClient.API == "https://my-api.plantnet.org/v2"
    assert BotAIClient.BASE == "https://ai.plantplus.cn/api_tools"


# ====================================================================================== real services
class CountingSession(Session):
    def __init__(self, handler, shared):
        super().__init__(handler)
        self.closed = 0
        if shared:
            self.pbi_shared = True       # what net.SharedSessions marks its sessions with

    def close(self):
        self.closed += 1


def test_clients_keep_shared_sessions_open(env):
    """A shared session (net.SharedSessions) survives the call so the next one reuses its
    connection; a fresh one (plain factory) is still closed after each call."""
    kv, quota, _ = env
    pn_body = [{"id": "k-china", "title": "China"}]
    ba_body = {"success": True, "data": [{"拉丁名": "Ficus hirta", "accepted_name": "Ficus hirta"}]}
    for shared in (True, False):
        pn_s = CountingSession(lambda m, u, kw: response(200, pn_body), shared)
        pn = PlantNetClient(Secrets(plantnet_api_key=PN_KEY), kv, quota, pn_s.factory)
        pn.test_key()
        pn.test_key()
        ba_s = CountingSession(lambda m, u, kw: response(200, ba_body), shared)
        ba = BotAIClient(Secrets(), kv, quota, ba_s.factory, sleep=lambda s: None)
        ba.test_key("typed-key-1234")
        assert len(pn_s.calls) == 2 and len(ba_s.calls) == 1
        assert (pn_s.closed, ba_s.closed) == ((0, 0) if shared else (2, 1))


@pytest.mark.network
def test_real_plantnet_key(tmp_path):
    if not os.environ.get("PLANTNET_API_KEY"):
        pytest.skip("PLANTNET_API_KEY not set")
    from florasort import net
    from florasort.config import Config
    from florasort.secrets import SecretStore
    cfg = Config(tmp_path / "config.json")
    client = PlantNetClient(SecretStore(tmp_path / "secrets.json"), KvCache(tmp_path / "c.sqlite"),
                            Quota(tmp_path / "q.json"), lambda: net.session(cfg))
    out = client.test_key()           # no identification quota spent
    assert out["ok"] and any(p["id"] == "k-china" for p in out["projects"])


@pytest.mark.network
def test_real_taxonclean(tmp_path):
    if not os.environ.get("BOTAI_API_KEY"):
        pytest.skip("BOTAI_API_KEY not set")
    from florasort import net
    from florasort.config import Config
    from florasort.secrets import SecretStore
    cfg = Config(tmp_path / "config.json")
    client = BotAIClient(SecretStore(tmp_path / "secrets.json"), KvCache(tmp_path / "c.sqlite"),
                         Quota(tmp_path / "q.json"), lambda: net.session(cfg))
    out = client.taxon_match(["Ficus hirta"])
    assert "Ficus hirta" in out and out["Ficus hirta"].get("accepted_name")
