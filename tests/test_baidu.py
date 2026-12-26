"""百度植物识别: client (sources/baidu.py), Chinese -> scientific names (names/latin.py), its rules in the
fusion, and the source in a batch, in the settings and in a batch record. No network."""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pytest
import requests
from PIL import Image

from batch_helpers import PLANTS, FakeChecklists, make_ctx, photo_folder
from conftest import LiveServer
from fakes import FakeBaidu, FakeBotAI, FakeLatin, FakePlantNet, make_jpeg
from florasort import logs, mover, transfer
from florasort.app import shutdown, start_server
from florasort.cache import KvCache
from florasort.cli import build_parser
from florasort.config import Config
from florasort.errors import NoKey, PbiError, QuotaExhausted, Upstream
from florasort.fusion import confidence, fuse, group_calibrated
from florasort.names import latin as latin_mod
from florasort.names.latin import LatinNames, by_chinese_name
from florasort.pipeline import BatchOptions
from florasort.quota import Quota
from florasort.sources import baidu
from florasort.sources.baidu import BaiduClient, average
from test_sources import Secrets, Session, response

AK, SK, TOKEN = "FAKEbaiduAPIkey0123456789", "FAKEbaiduSECRETkey9876543210", "24.faketokenfaketoken.2592000.1.282335-1"


# ============================================================================================= client
def count(quota, key=AK):
    b = quota.baidu(baidu.key_id(key))
    return b["used"], b["refused"]


def never_sent(exc):
    exc.pbi_sent = False                    # as net.py notes it
    return exc


class Server:
    """The two endpoints; `say`: what the plant endpoint answers, one per call, the last one for ever."""

    def __init__(self, *say, token=None):
        self.say = list(say) or [{"result": [{"name": "粗叶榕", "score": 0.91, "baike_info": {"description": "粗叶榕（学名：Ficus hirta Vahl）" + "字" * 400}}]}]
        self.token = token or {"access_token": TOKEN, "expires_in": 2592000}
        self.tokens = self.plants = 0
        self.session = Session(self)

    def __call__(self, method, url, kw):
        assert method == "POST" and url.startswith("https://aip.baidubce.com/")
        if "oauth" in url:
            self.tokens += 1
            t = dict(self.token)
            if "access_token" in t and self.tokens > 1:
                t["access_token"] += f"-{self.tokens}"
            return response(200, t)
        self.plants += 1
        out = self.say[min(self.plants, len(self.say)) - 1]
        if isinstance(out, type) and issubclass(out, Exception):
            said = f"HTTPSConnectionPool: Max retries exceeded with url: {url}?access_token={kw['params']['access_token']}"
            return never_sent(out(said))
        return out if isinstance(out, (requests.Response, Exception)) else response(200, out)


@pytest.fixture
def env(tmp_path):
    kv, quota = KvCache(tmp_path / "cache.sqlite"), Quota(tmp_path / "quota.json")
    slept = []

    def client(server, **keys):
        keys = keys or {"baidu_api_key": AK, "baidu_secret_key": SK}
        return BaiduClient(Secrets(**keys), kv, quota, server.session.factory, sleep=slept.append)
    photo = str(make_jpeg(tmp_path / "IMG_1.jpg", (30, 120, 60), taken="2021:08:30 10:00:00", gps=(22.31, 111.6), size=(1700, 1100)))
    yield client, kv, quota, photo, slept
    kv.close()


def test_photo_is_sent_clean_and_asked_once(env):
    client, kv, quota, photo, _ = env
    srv = Server()
    c = client(srv)
    got = c.photo(photo, "a" * 20)
    assert got[0]["name"] == "粗叶榕" and got[0]["score"] == 0.91 and got[0]["text"].startswith("粗叶榕（学名：Ficus hirta") and len(got[0]["text"]) == 300
    _m, url, kw = srv.session.calls[1]
    assert url.endswith("/rest/2.0/image-classify/v1/plant") and kw["params"] == {"access_token": TOKEN} and kw["data"]["baike_num"] == 5
    sent = base64.b64decode(kw["data"]["image"])
    with Image.open(io.BytesIO(sent)) as im:
        assert max(im.size) == 1280 and not im.getexif() and im.format == "JPEG"
    assert srv.session.calls[0][2]["data"] == {"grant_type": "client_credentials", "client_id": AK, "client_secret": SK}
    assert c.photo(photo, "a" * 20) == got and c.cached("a" * 20) == got and c.cached("b" * 20) is None
    c.photo(photo, "b" * 20)
    assert srv.tokens == 1 and srv.plants == 2 and count(quota) == (2, None)                              # one token for all


def test_an_empty_answer_counts_as_one(env):
    client, _kv, _q, photo, _ = env
    srv = Server({"result": [{"name": "非植物", "score": 0.7}, {"name": "", "score": 1}, {"name": "x"}, "?", {"name": "榕", "score": float("nan")}]})
    c = client(srv)
    assert c.photo(photo, "a" * 20) == [{"name": "非植物", "score": 0.7, "text": ""}] == c.photo(photo, "a" * 20) and srv.plants == 1


def test_a_photo_under_way_is_waited_for(env):
    import threading
    client, _kv, _q, photo, _ = env
    srv, go = Server(), threading.Event()
    c, real, got = client(srv), srv.session.post, []
    srv.session.post = lambda url, **kw: ("oauth" not in url and go.wait(10), real(url, **kw))[1]
    threads = [threading.Thread(target=lambda: got.append(c.photo(photo, "a" * 20))) for _ in range(3)]
    for t in threads:
        t.start()
    go.set()
    for t in threads:
        t.join(10)
    assert len(got) == 3 and got[0] == got[1] == got[2] and srv.plants == 1 and not c._asking


def test_calls_keep_their_distance(env):
    client, _kv, _q, photo, slept = env
    c = client(Server())
    now = [100.0]
    c._clock, c._sleep = (lambda: now[0]), (lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    for i in range(3):
        c.photo(photo, str(i) * 20)
    assert len(slept) == 2 and all(abs(s - baidu.MIN_INTERVAL) < 1e-6 for s in slept)


def test_the_token_is_kept_for_a_month(env):
    client, _kv, _q, photo, _ = env
    for life, day, tokens in ((2592000, 29, 1), (2592000, 31, 2), (None, 0.9, 1), (None, 1.1, 2), ("x", 1.1, 2)):
        srv, now = Server(token={"access_token": TOKEN, "expires_in": life}), [100.0]
        c = client(srv)
        c._clock = lambda: now[0]
        c._token(c._keys())
        now[0] += day * 86400
        c._token(c._keys())
        assert srv.tokens == tokens, (life, day)


@pytest.mark.parametrize("code, msg, exc, kind, said", [
    (17, "Open api daily request limit reached", QuotaExhausted, "BAIDU_QUOTA", "daily request limit"),
    (19, "Open api total request limit reached", QuotaExhausted, "BAIDU_QUOTA", "total request limit"),
    (6, "No permission to access data", Upstream, "BAIDU_AUTH", "勾选"),
    (14, "IAM Certification failed", Upstream, "BAIDU_AUTH", "API Key"),
    (216100, "invalid param", Upstream, "UPSTREAM", "invalid param")])
def test_refusals_that_are_not_asked_again(env, code, msg, exc, kind, said):
    client, kv, quota, photo, _ = env
    srv = Server({"error_code": code, "error_msg": msg})
    with pytest.raises(exc) as e:
        client(srv).photo(photo, "a" * 20)
    assert e.value.code == kind and said in e.value.message and srv.plants == 1 and kv.count("baidu") == 0
    assert "今日" not in e.value.message and "明天" not in e.value.message
    assert bool(count(quota)[1]) == (kind == "BAIDU_QUOTA") and count(quota)[0] == 1


def test_busy_server_is_asked_again(env):
    client, _kv, quota, photo, _ = env
    ok = {"result": [{"name": "薜荔", "score": 0.5}]}
    srv = Server({"error_code": 18, "error_msg": "Open api qps request limit reached"}, ok)
    quota.baidu_exhausted(baidu.key_id(AK))
    assert client(srv).photo(photo, "a" * 20)[0]["name"] == "薜荔" and srv.plants == 2
    assert count(quota) == (2, None)                                         # an answer: not used up after all
    srv = Server({"error_code": 18, "error_msg": "Open api qps request limit reached"})
    with pytest.raises(Upstream) as e:
        client(srv).photo(photo, "b" * 20)
    assert e.value.code == "UPSTREAM" and srv.plants == baidu.TRIES


LOST = [requests.ReadTimeout("read"), requests.exceptions.ChunkedEncodingError("cut off"), requests.ConnectionError("Connection aborted."),
        response(504, text="<html>gateway timeout</html>"), response(200, text="")]


@pytest.mark.parametrize("lost", LOST, ids=["timeout", "cut off", "aborted", "504", "empty"])
def test_a_lost_answer_is_counted_and_not_asked_for_again(env, lost):
    """Baidu has had the photo: sending it once more would cost a second call."""
    client, _kv, quota, photo, _ = env
    srv = Server()
    srv.say = [lost]
    srv.session.handler = lambda m, url, kw: srv(m, url, kw)
    with pytest.raises(Upstream):
        client(srv).photo(photo, "a" * 20)
    assert srv.plants == 1 and count(quota)[0] == 1


@pytest.mark.parametrize("exc", [requests.ConnectTimeout("t"), never_sent(requests.exceptions.ProxyError("p")), never_sent(requests.exceptions.SSLError("s")),
                                 never_sent(requests.ConnectionError("refused")), requests.exceptions.InvalidSchema("Missing dependencies for SOCKS support."),
                                 requests.exceptions.InvalidProxyURL("http://:9")], ids=lambda e: type(e).__name__)
def test_no_connection_is_told_and_costs_nothing(env, exc):
    client, _kv, quota, photo, _ = env
    srv = Server()
    c = client(srv)
    for where in ("oauth", "plant"):
        srv.session.handler = lambda m, url, kw: exc if where in url else srv(m, url, kw)
        with pytest.raises(Upstream) as e:
            c.photo(photo, "a" * 20)
        assert e.value.code == "NETWORK" and "无法连接百度" in e.value.message and count(quota)[0] == 0
        c._token(c._keys()) if where == "plant" else None
    assert len([1 for _m, u, _k in srv.session.calls if "plant" in u]) <= 1


def test_errors_that_say_ask_again_do_not_condemn_the_photo(env):
    """216630 "recognize error": Baidu's list says 请再次请求, so nothing is kept about the photo."""
    client, kv, quota, photo, _ = env
    for code in (216630, 216634, 336000, 282810):
        with pytest.raises(Upstream) as e:
            client(Server({"error_code": code, "error_msg": "recognize error"})).photo(photo, "a" * 20)
        assert e.value.code == "UPSTREAM" and kv.count("baidu") == 0


def test_odd_answers_of_a_foreign_record_are_not_used(env):
    client, kv, _q, _p, _ = env
    c = client(Server())
    good = {"name": "薜荔", "score": 0.5, "text": ""}
    for odd in ({"name": 5, "score": 0.5}, {"name": ["x"], "score": 0.5}, {"name": "x", "score": 0.5, "text": 7}, {"name": "x", "score": "y"}, {"name": "x", "score": 1e308}, {"name": "x", "score": float("nan")}, 3):
        kv.put("baidu", "f" * 20, [odd, good])
        assert c.cached("f" * 20) == [good]
        kv.put("baidu", "f" * 20, [odd])
        assert c.cached("f" * 20) is None               # asked again, not an error for good
    kv.put("baidu", "f" * 20, [])
    assert c.cached("f" * 20) == []


def test_a_refused_photo_is_not_paid_for_again(env):
    client, _kv, quota, photo, _ = env
    srv = Server({"error_code": 216201, "error_msg": "image format error"})
    c = client(srv)
    assert c.photo(photo, "a" * 20) == [] == c.photo(photo, "a" * 20) and srv.plants == 1 and count(quota)[0] == 1
    assert average([[], [{"name": "甲", "score": 0.8}]], {"甲": "Aus bus"})[0] == [("Aus bus", 0.8)]          # the other photo's answer counts in full


def test_threads_that_wait_for_a_token_give_up_together(env):
    import threading
    client, _kv, _q, photo, _ = env
    srv, go, got = Server(), threading.Event(), []

    def handler(m, url, kw):
        srv.tokens += 1
        go.wait(10)
        return requests.ConnectTimeout("t")
    srv.session.handler = handler
    c = client(srv)

    def ask(i):
        try:
            c.photo(photo, str(i) * 20)
        except Upstream as exc:
            got.append(exc.code)
    threads = [threading.Thread(target=ask, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    import time
    time.sleep(0.6)
    go.set()
    for t in threads:
        t.join(10)
    assert got == ["NETWORK"] * 3 and srv.tokens == 1


def test_drain_waits_for_what_is_under_way(env):
    import threading
    import time
    client, kv, _q, photo, _ = env
    srv, go = Server(), threading.Event()
    c, real = client(srv), srv.session.post
    srv.session.post = lambda url, **kw: ("oauth" not in url and go.wait(10), real(url, **kw))[1]
    t = threading.Thread(target=c.photo, args=(photo, "a" * 20))
    t.start()
    while not c._asking:
        time.sleep(0.01)
    c.drain(0.05)
    assert c._asking and kv.count("baidu") == 0
    threading.Timer(0.3, go.set).start()
    c.drain(10)
    assert not c._asking and kv.count("baidu") == 1
    t.join(10)


def test_an_old_token_is_replaced_once(env):
    client, _kv, _q, photo, _ = env
    old = {"error_code": 111, "error_msg": "Access token expired"}
    srv = Server(old, {"result": [{"name": "薜荔", "score": 0.5}]})
    assert client(srv).photo(photo, "a" * 20) and srv.tokens == 2
    assert srv.session.calls[-1][2]["params"]["access_token"] == TOKEN + "-2"
    srv = Server(old)
    with pytest.raises(Upstream) as e:
        client(srv).photo(photo, "b" * 20)
    assert e.value.code == "BAIDU_AUTH" and srv.tokens == 2 and srv.plants == 2


def test_the_token_runs_out(env):
    client, _kv, _q, photo, _ = env
    srv = Server()
    c = client(srv)
    now = [0.0]
    c._clock = lambda: now[0]
    c.photo(photo, "a" * 20)
    now[0] = 2592000 - 1800
    c.photo(photo, "b" * 20)
    assert srv.tokens == 2


@pytest.mark.parametrize("answer, word", [("unknown client id", "API Key"), ("Client authentication failed", "Secret Key"), ("", "API Key 或 Secret Key")])
def test_refused_keys_say_which(env, answer, word):
    client, _kv, _q, photo, _ = env
    srv = Server(token={"error": "invalid_client", "error_description": answer})
    with pytest.raises(Upstream) as e:
        client(srv).photo(photo, "a" * 20)
    assert e.value.code == "BAIDU_AUTH" and f"这个 {word}" in e.value.message and srv.plants == 0


def test_nothing_told_holds_a_key_or_the_token(env, caplog):
    client, _kv, _q, photo, _ = env
    caplog.set_level(logging.DEBUG)
    for srv in (Server(requests.ConnectionError), Server(requests.ReadTimeout), Server(response(502, text=f"<html>{TOKEN} {SK}</html>")),
                Server({"error_code": 336000, "error_msg": f"bad {TOKEN} {AK}"}), Server({"odd": f"{TOKEN} {SK}"})):
        with pytest.raises(Upstream) as e:
            client(srv).photo(photo, "a" * 20)
        told = f"{e.value.message} {e.value.detail} {e.value!r} {caplog.text}"
        assert not any(x in told for x in (TOKEN, AK, SK)), told
        assert e.value.__cause__ is None and (e.value.__context__ is None or e.value.__suppress_context__)
    line = logs.redact(f'POST /x?access_token={"q" * 30}&a=1 {{"access_token": "{"q" * 30}", "client_secret": "{"q" * 30}"}} client_secret={"q" * 30}')
    assert "q" * 5 not in line and "&a=1" in line


def test_both_keys_are_needed(env):
    client, _kv, _q, photo, _ = env
    srv = Server()
    for keys in ({"baidu_api_key": AK}, {"baidu_secret_key": SK}, {"x": ""}):
        c = client(srv, **keys)
        assert c.configured() is False
        with pytest.raises(NoKey):
            c.photo(photo, "a" * 20)
    assert client(srv).configured() is True and not srv.session.calls


def test_test_key_asks_for_a_real_answer(env):
    client, kv, quota, _photo, _ = env
    srv = Server({"result": [{"name": "非植物", "score": 0.9}]})
    assert client(srv, x="").test_key(AK, SK)["ok"] is True and srv.plants == 1       # typed, not saved
    assert client(srv, baidu_secret_key=SK).test_key(AK)["ok"] is True
    assert kv.count("baidu") == 0 and count(quota)[0] == 2
    other = client(Server({"error_code": 19, "error_msg": "Open api total request limit reached"}))
    with pytest.raises(QuotaExhausted):
        other.test_key("ANOTHERkey0123456789abcd", SK)                              # only tried out: says nothing about the saved one
    assert count(quota) == (2, None) and count(quota, "ANOTHERkey0123456789abcd")[1]
    with pytest.raises(NoKey):
        client(srv, x="").test_key(AK)
    with pytest.raises(Upstream) as e:                                              # the keys are right, the interface is not ticked
        client(Server({"error_code": 6, "error_msg": "No permission to access data"})).test_key()
    assert "植物识别" in e.value.message


def test_an_unreadable_photo(env, tmp_path):
    client, _kv, _q, _photo, _ = env
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"no picture")
    srv = Server()
    with pytest.raises(PbiError) as e:
        client(srv).photo(str(bad), "a" * 20)
    assert e.value.code == "INTERNAL" and not srv.session.calls


def test_average():
    a = [{"name": "甲", "score": 0.8}, {"name": "乙", "score": 0.1}, {"name": "非植物", "score": 0.05}]
    b = [{"name": "丙", "score": 0.6}, {"name": "甲", "score": 0.2}]
    ranked, cn = average([a, b], {"甲": "Aus bus", "丙": "Aus bus"})
    assert [(n, round(p, 3)) for n, p in ranked] == [("Aus bus", 0.8), ("cn:乙", 0.05)] and cn == {"Aus bus": "甲"}      # two names of one species
    assert average([[{"name": "非植物", "score": 0.9}], a], {})[0][0] == ("cn:甲", 0.4)
    assert average([], {}) == ([], {})


# ====================================================================================== quota, settings
def test_quota_counts_for_good(tmp_path, monkeypatch):
    q = Quota(tmp_path / "quota.json")
    q.baidu_add(2, "k1")
    q.baidu_exhausted("k1")
    first = q.baidu("k1")["refused"]
    assert Quota(tmp_path / "quota.json").baidu("k1")["used"] == 2 and first
    monkeypatch.setattr("florasort.quota.now_iso", lambda: "2027-02-01T10:00:00")
    q.baidu_exhausted("k1")
    assert q.baidu("k1")["refused"] == "2027-02-01T10:00:00"                        # the last time, not the first
    q.botclip_add(1)
    q.baidu_ok("k1")
    q.baidu_add(1, "k2")                                                            # another account, for a while
    assert q.baidu("k1") == {"used": 2, "refused": None} and q.baidu("k2")["used"] == 1 and q.botclip_used() == 1
    assert q.baidu("k3") == {"used": 0, "refused": None}
    (tmp_path / "quota.json").write_text('{"baidu": {"used": "x", "k": {"used": "x", "refused": 3}, "refused": 3}}', encoding="utf-8")
    assert q.baidu("k") == {"used": 0, "refused": None}


def test_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"schema": 4, "fusion": {"weights": {"plantnet": 1.0, "botclip": 1.0}}}), encoding="utf-8")
    cfg = Config(tmp_path / "config.json")                  # of a version that did not know it
    assert cfg.get("baidu") == {"enabled": True, "photos_per_group": 2} and cfg.get("fusion.weights.baidu") == 1.0
    assert cfg.update({"baidu": {"photos_per_group": 3}})["baidu"]["photos_per_group"] == 3
    with pytest.raises(PbiError):
        cfg.update({"baidu": {"photos_per_group": 6}})


# ========================================================================================= fusion rules
def level(active=None, **sources):
    best = fuse(sources, lambda n: n)[0]
    return confidence(best, list(sources) if active is None else active)


def test_confidence_rules():
    hi, lo = [("A a", 0.3)], [("B b", 0.2)]
    assert level(baidu=hi, bioclip=hi) == ("高", True) and level(baidu=hi, checklist=hi) == ("高", True)
    assert level(plantnet=hi, baidu=hi) == ("高", True)                                     # no BioCLIP
    assert level(plantnet=hi, baidu=hi, bioclip=lo) == ("中", True)                         # BioCLIP says otherwise
    assert level(plantnet=[], baidu=hi, bioclip=hi) == ("低", True)                         # Pl@ntNet answered: nothing
    assert level(plantnet=lo, baidu=hi, bioclip=hi) == ("低", True)
    assert level(baidu=[("A a", 0.5)]) == ("中", True) and level(baidu=[("A a", 0.49)]) == ("低", True)
    assert level(botclip=hi, bioclip=hi) == ("高", False) and level(plantnet=hi, botclip=hi) == ("中", False)      # as before
    assert group_calibrated(True, True, ["plantnet", "baidu", "bioclip"]) and not group_calibrated(True, True, ["baidu", "botclip"])


# ================================================================================ Chinese -> scientific names
class Names:
    """A resolver that knows a few names; ids tell the species."""
    KNOWN = {"Ficus hirta": 1, "Ficus simplicissima": 1, "Ficus pumila": 2, "Macaranga tanarius": 3, "Taxus chinensis": 4}

    def accepted(self, n):
        words = " ".join(n.split()[:2])
        return {"name": {"Ficus simplicissima": "Ficus hirta"}.get(words, words), "source": "WCVP" if words in self.KNOWN else ""}

    def canonical_key(self, n):
        return f"w:{self.KNOWN[n]}" if n in self.KNOWN else "n:" + n

    def same_species_keys(self, n):
        return {self.canonical_key(n)} | ({"w:4"} if n == "Taxus wallichiana var. chinensis" else set())


class Wikidata:
    def __init__(self, **labels):
        self.labels, self.asked, self.fail = labels, [], None

    def __call__(self, method, url, kw):
        assert url == latin_mod.WIKIDATA and set(kw["data"]) == {"query"}
        if self.fail:
            return self.fail
        import re
        if "P1843" in kw["data"]["query"]:             # scientific names -> Chinese ones
            names = re.findall(r'"([A-Z][^"]+)"', kw["data"]["query"])
            self.asked.append(names)
            return response(200, {"results": {"bindings": [
                {"name": {"value": n}, "p": {"value": p}, "l": {"xml:lang": lang, "value": cn}} for n in names for p, lang, cn in self.labels.get(n, [])]}})
        names = list(dict.fromkeys(re.findall(r'"([^"]+)"@zh-cn', kw["data"]["query"])))
        self.asked.append(names)
        rows = [{"l": {"value": n}, "p": {"value": "http://www.w3.org/2000/01/rdf-schema#label" if lab else "http://www.w3.org/2004/02/skos/core#altLabel"},
                 "name": {"value": sci}} for n in names for lab, sci in self.labels.get(n, [])]
        return response(200, {"results": {"bindings": rows}})


@pytest.fixture
def latin(tmp_path):
    kv = KvCache(tmp_path / "cache.sqlite")

    def make(**labels):
        wd = Wikidata(**labels)
        return LatinNames(Names(), kv, Session(wd).factory), wd
    yield make
    kv.close()


def test_name_in_the_encyclopedia_text(latin):
    n, _ = latin()
    assert n.in_text("粗叶榕（学名：Ficus hirta Vahl），桑科榕属") == "Ficus hirta"
    assert n.in_text("人面子，拉丁学名：Garcinia xanthochymus Hook.f.") == "Garcinia xanthochymus"          # no hybrid sign
    assert n.in_text("薜荔 Ficus pumila Linn. 又名凉粉子") == "Ficus pumila"                              # not called a name, but it is one
    assert n.in_text("月季花 Chinese rose is a plant") == "" and n.in_text("") == "" and n.in_text("榕属（学名：Ficus sp.）") == ""
    assert n.in_text("字" * 250 + "学名：Ficus hirta") == ""                                              # a later one is about something else
    for text in ("学名：*Actinidia coriacea*）", "拉丁学名： Actinidia coriacea Dunn", "学名为Actinidia coriacea", "学名柚（Actinidia coriacea）", "学名Actinidia coriacea，"):
        assert n.in_text("某植物（" + text) == "Actinidia coriacea", text
    assert n.in_text("米兰达猪笼草（学名：*Nepenthes 'Miranda'*）是园艺种，亲本为大猪笼草（*Nepenthes maxima*）") == ""            # a cultivar, not its parent
    assert n.in_text("白金羽花，拉丁学名在不同分类系统中有争议，包括Justicia croceochlamys和Schaueria flavicoma") == ""
    assert n.in_text("松属（学名：Pinus L.），常见的有Pinus massoniana") == "" and n.in_text("红豆杉（学名：Taxus wallichiana var. chinensis）") == "Taxus wallichiana"


def test_lookup_order_and_no_guessing(latin):
    n, wd = latin(血桐=[(True, "Macaranga tanarius")], 薜荔=[(True, "Ficus pumila"), (False, "Ficus hirta")], 两可=[(True, "Ficus pumila"), (True, "Ficus hirta")],
                  又名=[(False, "Ficus hirta"), (False, "Ficus simplicissima")], 红豆杉=[(True, "Taxus wallichiana var. chinensis"), (True, "Taxus chinensis")],
                  榕属=[(True, "Ficus")])
    own = [{"我的": {"Ficus pumila"}, "粗叶榕": {"Ficus pumila"}, "重名": {"Ficus pumila", "Ficus hirta"}}, {"见过": {"Ficus simplicissima"}, "我的": {"Ficus hirta"}}]
    texts = {"粗叶榕": "学名：Ficus hirta Vahl", "我的": "", "见过": "", "重名": "", "血桐": "", "薜荔": "", "两可": "", "又名": "", "红豆杉": "", "榕属": "", "没有": ""}
    got, unasked = n.lookup(texts, own)
    assert got == {"粗叶榕": "Ficus hirta", "我的": "Ficus pumila", "见过": "Ficus simplicissima", "血桐": "Macaranga tanarius", "薜荔": "Ficus pumila",
                   "又名": "Ficus hirta", "红豆杉": "Taxus chinensis"} and unasked == []
    assert wd.asked == [["重名", "血桐", "薜荔", "两可", "又名", "红豆杉", "榕属", "没有"]]
    assert n.lookup(texts, own) == (got, []) and len(wd.asked) == 1                 # kept, also that there is nothing


def test_wikidata_misses_run_out_and_names_are_checked(latin):
    n, wd = latin(血桐=[(True, "Macaranga tanarius")])
    n.lookup({"血桐": "", "没有": ""})
    old = (date.today() - timedelta(days=latin_mod.MISS_DAYS + 1)).isoformat()
    for cn in ("血桐", "没有"):
        n.kv.put(latin_mod.NS, cn, {**n.kv.get(latin_mod.NS, cn), "at": old})
    n.lookup({"血桐": "", "没有": ""})
    assert wd.asked == [["血桐", "没有"], ["没有"]]
    got, unasked = n.lookup({'坏"@zh } SELECT': "", "latin only": "", "换\n行": ""})
    assert not got and not unasked and len(wd.asked) == 2                           # nothing but names goes into a query
    many = {f"名{i}": "" for i in range(latin_mod.BATCH + 5)}
    n.lookup(many)
    assert [len(x) for x in wd.asked[2:]] == [latin_mod.BATCH, 5]


def test_wikidata_out_of_reach(latin):
    n, wd = latin(血桐=[(True, "Macaranga tanarius")])
    wd.fail = requests.ConnectionError("down")
    got, unasked = n.lookup({"血桐": "", "粗叶榕": "学名：Ficus hirta"})
    assert got == {"粗叶榕": "Ficus hirta"} and unasked == ["血桐"] and n.kv.count(latin_mod.NS) == 0
    assert n.lookup({"血桐": ""}) == ({}, ["血桐"])                                   # a second time in a row: it is left alone
    wd.fail = None
    assert n.lookup({"血桐": ""}) == ({}, ["血桐"]) and not wd.asked
    n.fresh()                                                                       # the next run tries again
    assert n.lookup({"血桐": ""}) == ({"血桐": "Macaranga tanarius"}, [])
    wd.fail = response(200, {"odd": 1})
    assert n.lookup({"别的": ""}) == ({}, ["别的"])
    wd.fail = None
    assert n.lookup({"别的": ""}) == ({}, []) and n._failed == 0                      # one failure alone changes nothing


def test_chinese_names_from_wikidata(latin, monkeypatch):
    label, other, common = "http://www.w3.org/2000/01/rdf-schema#label", "http://www.w3.org/2004/02/skos/core#altLabel", "http://www.wikidata.org/prop/direct/P1843"
    n, wd = latin(**{"Eurya patentipila": [(label, "zh-tw", "長毛柃木"), (label, "zh", "长毛柃"), (label, "zh-hant", "長毛柃木")], "Ficus hirta": [(other, "zh-cn", "五指毛桃"), (common, "zh-hk", "粗葉榕")],
                     "Aaa bbb": [(label, "zh", "Aaa bbb")]})
    got = n.chinese(["Eurya patentipila", "Ficus hirta", "Aaa bbb", "Ficus hirta", 'x"} y'])
    assert got == {"Eurya patentipila": "长毛柃", "Ficus hirta": "粗葉榕"} and wd.asked == [["Eurya patentipila", "Ficus hirta", "Aaa bbb"]]       # the label first; in Latin it is none
    assert n.chinese(["Aaa bbb", "Ficus hirta"]) == {"Ficus hirta": "粗葉榕"} and len(wd.asked) == 1            # kept, also that there is none
    with n._lock:
        assert n.chinese(["Ficus hirta"]) == {"Ficus hirta": "粗葉榕"}                    # what is known does not wait for a question that is on its way
    wd.fail = requests.ConnectionError("down")
    assert n.chinese(["Ccc ddd"]) == {} and n.chinese(["Ccc ddd"]) == {}
    wd.fail = None
    assert n.chinese(["Ccc ddd"]) == {} and len(wd.asked) == 1                      # twice in a row: it is left alone for a while
    monkeypatch.setattr(latin_mod, "BACKOFF_S", 0)
    assert n.chinese(["Ccc ddd"]) == {} and len(wd.asked) == 2 and n._failed == 0


def test_a_typed_name_does_not_wait_long_for_wikidata(latin, monkeypatch):
    n, wd = latin()
    clock = [100.0]
    monkeypatch.setattr(latin_mod.time, "monotonic", lambda: clock[0])

    def silent(seconds):
        def fail(*_a, **_kw):
            clock[0] += seconds
            raise requests.ConnectTimeout("silent")
        return fail
    n._query = silent(5)
    assert n.lookup({"血桐": ""}, timeout=(5, 10)) == ({}, ["血桐"])                                            # one that took long is enough
    asked = []
    n._query = lambda *a: asked.append(a) or []
    assert n.lookup({"别的": ""}, timeout=(5, 10)) == ({}, ["别的"]) and not asked
    assert n.lookup({"建兰": ""}) == ({}, []) and len(asked) == 1 and n._failed == 0                               # a run asks all the same
    asked.clear()
    clock[0] += latin_mod.BACKOFF_S
    assert n.lookup({"别的": ""}, timeout=(5, 10)) == ({}, []) and len(asked) == 1
    n._query = silent(.1)
    n.lookup({"血桐": ""}, timeout=(5, 10))
    n._query = lambda *a: asked.append(a) or []
    assert n.lookup({"再问": ""}, timeout=(5, 10)) == ({}, []) and len(asked) == 2                                  # a hiccup is not


def test_one_name_per_species(latin):
    n, _ = latin()
    n.resolver.prefetch = lambda names, **kw: None
    assert n.one_name({"甲": "Ficus simplicissima", "乙": "Ficus hirta", "丙": "Ficus pumila"}) == {"甲": "Ficus simplicissima", "乙": "Ficus simplicissima", "丙": "Ficus pumila"}


def test_by_chinese_name():
    assert by_chinese_name({"A a": "甲", "B b": "甲", "C c": ""}) == {"甲": {"A a", "B b"}}


# =============================================================================================== a batch
@pytest.fixture
def folder(tmp_path) -> Path:
    return photo_folder(tmp_path / "photos")


@pytest.fixture
def make(tmp_path):
    made = []

    def _make(name="home", **overrides):
        made.append(make_ctx(tmp_path / name, **overrides))
        return made[-1]
    yield _make
    for ctx in made:
        shutdown(ctx)


def run(ctx, folder, *, state="done", **opts):
    bid, job = ctx.runner.start(str(folder), BatchOptions(**opts))
    assert job.wait(60)
    info = job.to_dict()
    assert info["state"] == state, info
    return bid, info


def groups(ctx, bid):
    return ctx.batches.load_results(bid)["groups"]


def fps(g):
    return [p["fp"] for p in g["photos"]]


def test_takes_part_in_every_group(make, folder):
    bd = FakeBaidu()
    ctx = make(baidu=bd)
    bid, info = run(ctx, folder)
    res = ctx.batches.load_results(bid)
    assert res["sources"] == ["Pl@ntNet", "百度", "BioCLIP·全库"] and res["settings"]["use_baidu"] is True and res["pending"]["baidu"] == []
    assert sorted(bd.calls) == sorted(f for g in res["groups"] for f in fps(g)[:2])          # the first two photos of each
    for g, (sci, _c) in zip(res["groups"], PLANTS):
        top = g["candidates"][0]
        assert g["status"]["baidu"] == "done" and g["errors"]["baidu"] == "" and top["sci"] == sci and g["confidence"] == "高"
        assert top["evidence"]["百度"] == {"p": 0.8, "rank": 1} and g["sources"]["百度"][0] == [0, 0.8] and "no_latin" not in g["baidu"]
        assert g["baidu"]["fps"] == fps(g)[:2] and sci in g["baidu"]["names"].values()
    assert not info["warnings"] and not info["notice"]


def test_without_keys_nothing_is_different(make, folder):
    ctx = make()
    bid, info = run(ctx, folder)
    res = ctx.batches.load_results(bid)
    assert res["sources"] == ["Pl@ntNet", "BioCLIP·全库"] and not info["warnings"]
    for g in res["groups"]:
        assert g["status"] == {"plantnet": "done", "bioclip": "done", "botclip": "off", "llm": "off"} and set(g["errors"]) == {"plantnet", "botclip"}
        assert "baidu" not in g and all("百度" not in c["evidence"] for c in g["candidates"])
    assert ctx.runner.preview(str(folder))["baidu"] == {"calls": 0, "configured": False}


def test_switched_off_for_a_batch(make, folder):
    bd = FakeBaidu()
    ctx = make(baidu=bd)
    bid, _ = run(ctx, folder, use_baidu=False)
    assert not bd.calls and all("baidu" not in g["status"] for g in groups(ctx, bid))
    opts = BatchOptions.from_dict({}, settings=ctx.batches.summary(bid)["settings"], config=ctx.config)
    assert opts.use_baidu is False and BatchOptions.from_dict({}, config=ctx.config).use_baidu is True
    ctx.config.update({"baidu": {"enabled": False}})
    assert BatchOptions.from_dict({}, config=ctx.config).use_baidu is False and BatchOptions.from_dict({"use_baidu": True}, config=ctx.config).use_baidu is True


def test_stands_in_when_plantnet_is_used_up(make, folder):
    pn, bd, bot = FakePlantNet(quota_left=0), FakeBaidu(), FakeBotAI()
    ctx = make(plantnet=pn, baidu=bd, botai=bot)
    bid, info = run(ctx, folder, botclip_mode="fallback")
    gs = groups(ctx, bid)
    assert all(g["confidence"] == "高" and g["calibrated"] == gs[0]["calibrated"] for g in gs) and not bot.calls
    assert all(g["status"]["plantnet"] == "pending" and g["status"]["botclip"] == "skipped" for g in gs)
    assert "4 组先用 百度、BioCLIP 识别" in info["notice"] and "不补跑也可以" in info["notice"]
    pn.refill()
    run(ctx, folder, retry=["plantnet"], botclip_mode="fallback")
    assert ctx.batches.summary(bid)["pending_groups"] == 0 and len(bd.calls) == 8          # Baidu was not asked again
    assert all(set(g["candidates"][0]["evidence"]) == {"Pl@ntNet", "百度", "BioCLIP·全库"} for g in groups(ctx, bid))


def test_bot_clip_only_when_both_are_missing(make, folder):
    bot = FakeBotAI()
    ctx = make(plantnet=FakePlantNet(quota_left=0), baidu=FakeBaidu(left=0), botai=bot, engine=None)
    bid, info = run(ctx, folder, botclip_mode="fallback", use_bioclip=False)
    assert len(bot.calls) == 8 and all(g["status"]["botclip"] == "done" and g["status"]["baidu"] == "pending" for g in groups(ctx, bid))
    assert "百度的识别次数已用完" in info["notice"] and any("total request limit" in w and "4 组待补跑" in w for w in info["warnings"])


def test_used_up_then_retried(make, folder):
    bd = FakeBaidu(left=3)
    ctx = make(baidu=bd)
    bid, info = run(ctx, folder)
    st = [g["status"]["baidu"] for g in groups(ctx, bid)]
    assert st.count("pending") == 2 and all(g["candidates"] and "total request limit" in g["errors"]["baidu"] for g in groups(ctx, bid) if g["status"]["baidu"] == "pending")
    assert "在百度控制台开通付费后" in info["notice"] and "今日" not in info["notice"] and "明天" not in info["notice"]
    assert ctx.batches.summary(bid)["pending"]["baidu"] == st.count("pending")
    bd.left = None
    _b, info = run(ctx, folder, retry=["baidu"], use_baidu=False)                         # a retry asks although it was switched off since
    assert info["result"]["groups_refreshed"] == 2 and len(bd.calls) == len(set(bd.calls)) == 7 and not info["notice"]     # no photo twice
    assert all(g["status"]["baidu"] == "done" and g["errors"]["baidu"] == "" for g in groups(ctx, bid))
    assert ctx.batches.summary(bid)["settings"]["use_baidu"] is False                       # the user's choice for the batch stays


def test_switching_it_off_ends_the_waiting(make, folder):
    """The free calls are used up and never paid for: the groups must not wait for ever."""
    bd = FakeBaidu(left=0)
    ctx = make(baidu=bd)
    bid, info = run(ctx, folder)
    assert ctx.batches.summary(bid)["pending"]["baidu"] == 4 and "不再等百度" in info["notice"]
    before = [{k: v for k, v in g.items() if k not in ("status", "errors")} for g in groups(ctx, bid)]
    _b, info = run(ctx, folder, use_baidu=False)
    assert ctx.batches.summary(bid)["pending_groups"] == 0 and not info["notice"]
    assert all("baidu" not in g["status"] and "baidu" not in g["errors"] for g in groups(ctx, bid))
    assert before == [{k: v for k, v in g.items() if k not in ("status", "errors")} for g in groups(ctx, bid)]
    # or the keys are gone, and the groups are identified anew
    run(ctx, folder, refresh=True)
    assert ctx.batches.summary(bid)["pending"]["baidu"] == 4
    bd._configured = False
    run(ctx, folder)
    assert ctx.batches.summary(bid)["pending"]["baidu"] == 4                                # they may come back
    run(ctx, folder, refresh=True)
    assert ctx.batches.summary(bid)["pending_groups"] == 0


def test_wrong_key_stops_at_once_and_a_dead_line_after_three(make, folder):
    for name, exc, most in (("a", Upstream("百度没有接受这组 key", code="BAIDU_AUTH"), 4), ("b", Upstream("无法连接百度", code="NETWORK"), 8)):
        bd = FakeBaidu()
        calls = []
        bd.photo = lambda p, f, exc=exc, calls=calls: (calls.append(f), (_ for _ in ()).throw(exc))[0]
        ctx = make(name, baidu=bd)
        bid, info = run(ctx, folder)
        assert all(g["status"]["baidu"] == "pending" and g["confidence"] == "高" for g in groups(ctx, bid)) and len(calls) <= most
        assert any("4 组待补跑" in w for w in info["warnings"])
        ctx.batches.delete(bid)


def test_no_longer_wait_for_baidu(make, folder):
    """The button of the batch list: also when Baidu was the only source, where no run is possible without it."""
    from florasort.errors import Conflict
    ctx = make(plantnet=FakePlantNet(configured=False), engine=None, baidu=FakeBaidu(left=2))
    bid, _ = run(ctx, folder, project="none", use_bioclip=False)
    was = ctx.batches.summary(bid)["pending"]["baidu"]
    assert was >= 2
    ctx.runner.no_baidu(bid)
    s = ctx.batches.summary(bid)
    assert s["pending_groups"] == 0 and s["settings"]["use_baidu"] is False and s["groups"] == 4
    assert sum(g["status"].get("baidu") == "done" for g in groups(ctx, bid)) == 4 - was and all("baidu" not in g["errors"] or not g["errors"]["baidu"] for g in groups(ctx, bid))
    ctx.jobs.find_active = lambda *a, **k: type("J", (), {"id": "j"})()
    with pytest.raises(Conflict):
        ctx.runner.no_baidu(bid)


def test_a_retry_of_plantnet_sends_nothing_to_baidu(make, folder):
    """A batch from before the keys were set: its groups never had Baidu, and only Pl@ntNet was asked for."""
    pn, bd = FakePlantNet(quota_left=2), FakeBaidu(configured=False)
    ctx = make(plantnet=pn, baidu=bd)
    bid, _ = run(ctx, folder)
    bd._configured = True
    pn.refill()
    make_jpeg(folder / "new.jpg", (9, 99, 9), taken="2021:08:31 10:00:00")
    _b, info = run(ctx, folder, retry=["plantnet"])
    gs = groups(ctx, bid)
    assert all(g["status"]["plantnet"] == "done" for g in gs) and [g["status"].get("baidu") for g in gs] == [None] * 4 + ["done"] and len(bd.calls) == 1      # the new photo
    run(ctx, folder, refresh=True)
    assert all(g["status"]["baidu"] == "done" for g in groups(ctx, bid))


def test_without_keys_nothing_is_said_about_baidu(make, folder):
    pn, bd = FakePlantNet(quota_left=2), FakeBaidu(left=0)
    ctx = make(plantnet=pn, baidu=bd)
    bid, _ = run(ctx, folder)
    bd._configured = False
    _b, info = run(ctx, folder, retry=["plantnet"])
    assert not any("百度" in w for w in info["warnings"]) and "2 组先用" in info["notice"] and info["result"]["pending"]["baidu"] == 0
    pn.refill()
    _b, info = run(ctx, folder, retry=["plantnet"])
    assert info["warnings"] == [] and not info["notice"]
    # switched off: photos the answer was made with are taken out, and the group does not begin to wait
    bd._configured, bd.left = True, None
    run(ctx, folder, refresh=True)
    g = groups(ctx, bid)[0]
    for p in g["photos"][:2]:
        mover.aside_photo(ctx.batches.dir(bid), 1, p["path"])
    _b, info = run(ctx, folder, use_baidu=False, changed=True)
    assert "baidu" not in groups(ctx, bid)[0]["status"] and info["warnings"] == [] and ctx.batches.summary(bid)["pending"]["baidu"] == 0


def test_a_photo_baidu_always_fails_on_does_not_hold_up_its_group(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    ctx = make(baidu=FakeBaidu(fail={fingerprint(str(photos[0])): Upstream("百度返回错误（internal error）", code="UPSTREAM")}))
    bid, info = run(ctx, folder)
    g = groups(ctx, bid)[0]
    assert g["status"]["baidu"] == "done" and g["baidu"]["fps"] == [fps(g)[1]] and not info["warnings"]


def test_a_refused_photo_is_no_answer(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    one, two = (fingerprint(str(p)) for p in photos[:2])
    bd = FakeBaidu({one: []}, fail={two: QuotaExhausted("用完", code="BAIDU_QUOTA")})
    ctx = make(baidu=bd)
    bid, _ = run(ctx, folder)
    assert groups(ctx, bid)[0]["status"]["baidu"] == "pending"                              # the other photo is still to be asked
    bd.fail.clear()
    run(ctx, folder, retry=["baidu"])
    g = groups(ctx, bid)[0]
    assert g["status"]["baidu"] == "done" and g["baidu"]["fps"] == [two] and bd.calls.count(one) == 1
    # both refused: said, and not asked again
    ctx = make("h2", baidu=(bd := FakeBaidu({one: [], two: []})))
    bid, _ = run(ctx, folder)
    g = groups(ctx, bid)[0]
    assert g["status"]["baidu"] == "error" and "没有接受" in g["errors"]["baidu"] and "baidu" not in g and g["candidates"]
    run(ctx, folder, refresh=True)
    assert bd.calls.count(one) == bd.calls.count(two) == 1


def test_no_photo_twice_in_a_run_when_the_order_changes(make, folder):
    """Three photos: one known, one lost on the way. What was seen comes first, so the order is another one later."""
    from florasort.imaging import fingerprint
    asked = []

    class Lossy(FakeBaidu):
        def photo(self, path, fp):
            if self.cached(fp) is None:
                asked.append(fp)
            return super().photo(path, fp)
    f = [fingerprint(str(p)) for p in sorted(folder.glob("*.jpg"))]
    ctx = make(baidu=Lossy(fail={f[1]: Upstream("x", code="NETWORK")}))
    ctx.config.update({"baidu": {"photos_per_group": 3}})
    ctx.baidu._cache[f[2]] = [{"name": "粗叶榕", "score": 0.8, "text": "粗叶榕（学名：Ficus hirta）"}]
    run(ctx, folder)
    assert asked.count(f[1]) == 1


def test_an_unfinished_batch_takes_all_paid_answers_along(make, folder):
    a = make("a", baidu=(bd := FakeBaidu()))
    bid, _ = run(a, folder)
    res = a.batches.load_results(bid)
    a.kv.put_many("baidu", {f: bd.cached(f) for f in bd.calls})
    left = [f for g in res["groups"][2:] for f in fps(g)[:2]]
    res.update(groups=res["groups"][:2], incomplete=True, ungrouped=left)
    a.batches.save_results(bid, res)
    transfer.export_batch(a.batches, a.kv, bid, folder)
    b = make("b")
    transfer.import_batch(b.batches, b.kv, folder)
    assert set(b.kv.items("baidu")) == set(bd.calls)
    for odd in ("x", 3, {"a": 1}, [1, None], None):
        assert transfer._ungrouped({"ungrouped": odd}) == []


def test_a_cancelled_run_notes_the_photos_to_come(make, folder):
    from florasort.pipeline import _Run
    ctx = make(baidu=(bd := FakeBaidu()))
    real = _Run.identify

    def identify(self, *a):
        real(self, *a)
        self.groups = self.groups[:1]
        raise RuntimeError("stopped")
    _Run.identify = identify
    try:
        bid, job = ctx.runner.start(str(folder), BatchOptions())
        assert job.wait(60)
    finally:
        _Run.identify = real
    res = ctx.batches.load_results(bid)
    assert res["incomplete"] and len(res["ungrouped"]) == len(set(res["ungrouped"])) == 9 and not set(res["ungrouped"]) & set(fps(res["groups"][0]))
    run(ctx, folder)
    assert "ungrouped" not in ctx.batches.load_results(bid) and len(bd.calls) == 8


def test_errors_of_the_server_stop_it_too(make, tmp_path):
    """Each costs a call: not one or two per group for a whole batch, and the user is told."""
    many = photo_folder(tmp_path / "many", [PLANTS[i % len(PLANTS)] for i in range(12)], per_plant=2)
    ctx = make()
    srv = Server({"error_code": 282000, "error_msg": "internal error"})
    ctx.baidu = BaiduClient(Secrets(baidu_api_key=AK, baidu_secret_key=SK), ctx.kv, ctx.quota, srv.session.factory, sleep=lambda _s: None)
    bid, info = run(ctx, many)
    n = len(groups(ctx, bid))
    assert n > 6 and srv.plants <= 4 * baidu.TRIES and count(ctx.quota)[0] == srv.plants
    assert all(g["status"]["baidu"] == "pending" for g in groups(ctx, bid)) and any("internal error" in w and f"{n} 组待补跑" in w for w in info["warnings"])


def test_one_group_that_got_no_answer_is_mentioned(make, folder):
    from florasort.imaging import fingerprint
    first = sorted(folder.glob("*.jpg"))[:2]
    ctx = make(baidu=FakeBaidu(fail={fingerprint(str(p)): Upstream("百度返回错误（busy）", code="UPSTREAM") for p in first}))
    bid, info = run(ctx, folder)
    assert [g["status"]["baidu"] for g in groups(ctx, bid)] == ["pending", "done", "done", "done"] and any("busy" in w and "1 组待补跑" in w for w in info["warnings"])


def test_a_photo_that_cannot_be_asked_does_not_cost_the_others(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    bad = {fingerprint(str(photos[0])): PbiError("读取照片失败，无法发送给百度"), **{fingerprint(str(p)): PbiError("读取照片失败，无法发送给百度") for p in photos[3:5]}}
    ctx = make(baidu=FakeBaidu(fail=bad))
    bid, _ = run(ctx, folder)
    a, b = groups(ctx, bid)[:2]
    assert a["status"]["baidu"] == "done" and a["baidu"]["fps"] == [fps(a)[1]] and a["candidates"][0]["evidence"]["百度"]["p"] == 0.8
    assert b["status"]["baidu"] == "error" and "读取照片失败" in b["errors"]["baidu"] and "baidu" not in b and b["candidates"]


def test_more_photos_per_group_with_the_calls_used_up(make, folder):
    bd = FakeBaidu(left=8)
    ctx = make(baidu=bd)
    bid, _ = run(ctx, folder)
    ctx.config.update({"baidu": {"photos_per_group": 3}})
    run(ctx, folder, refresh=True)
    assert all(g["status"]["baidu"] == "done" and g["confidence"] == "高" and len(g["baidu"]["fps"]) == 2 for g in groups(ctx, bid))


@pytest.mark.parametrize("gone", ["quota", "key", "nothing"])
def test_the_answer_survives_deleted_photos(make, folder, monkeypatch, gone):
    from florasort import trash
    monkeypatch.setattr(trash, "recycle", lambda p: os.remove(p))
    monkeypatch.setattr(trash, "can_recycle", lambda p: True)
    pn, bd = FakePlantNet(quota_left=0), FakeBaidu()
    ctx = make(plantnet=pn, baidu=bd)
    bid, _ = run(ctx, folder)
    g = groups(ctx, bid)[0]
    for p in g["photos"][:2]:
        mover.delete_photo(ctx.batches.dir(bid), 1, p["path"])
    bd.left, bd._configured = (0 if gone == "quota" else None), gone != "key"
    pn.refill()
    n = len(bd.calls)
    run(ctx, folder, retry=["plantnet"])
    now = groups(ctx, bid)[0]
    assert now["status"]["baidu"] == "done" and now["candidates"][0]["evidence"]["百度"] == g["candidates"][0]["evidence"]["百度"] and len(bd.calls) == n
    if gone != "nothing":                       # identified anew, but the photo that is left cannot be asked: better the old answer than none
        run(ctx, folder, refresh=True)
        now = groups(ctx, bid)[0]
        assert now["status"]["baidu"] == "done" and now["baidu"]["fps"] == g["baidu"]["fps"]
        bd.left, bd._configured = None, True
        run(ctx, folder, refresh=True)
        assert groups(ctx, bid)[0]["baidu"]["fps"] == [now["photos"][2]["fp"]]


def test_names_of_one_species_count_together(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    a, b = [("鹅掌柴", 0.55, "Schefflera heptaphylla"), ("九节", 0.4, "Psychotria asiatica")], [("鸭脚木", 0.5, "Heptapleurum heptaphyllum"), ("九节", 0.4, "Psychotria asiatica")]
    lat = FakeLatin()
    lat.one_name = lambda m: {cn: "Schefflera heptaphylla" if s == "Heptapleurum heptaphyllum" else s for cn, s in m.items()}
    ctx = make(plantnet=FakePlantNet(configured=False), engine=None, latin=lat, baidu=FakeBaidu({fingerprint(str(photos[0])): a, fingerprint(str(photos[1])): b}))
    bid, _ = run(ctx, folder, project="none", use_bioclip=False)
    g = groups(ctx, bid)[0]
    assert g["candidates"][0]["sci"] == "Schefflera heptaphylla" and g["candidates"][0]["evidence"]["百度"]["p"] == 0.525 and g["confidence"] == "中"


def test_the_text_of_either_photo_counts(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    for first in (0, 1):
        rows = {fingerprint(str(photos[first])): [("暗罗", 0.8, "Polyalthia suberosa")], fingerprint(str(photos[1 - first])): [("暗罗", 0.8)]}
        ctx = make(f"h{first}", plantnet=FakePlantNet(configured=False), engine=None, baidu=FakeBaidu(rows))
        bid, _ = run(ctx, folder, project="none", use_bioclip=False)
        assert groups(ctx, bid)[0]["candidates"][0]["sci"] == "Polyalthia suberosa"


def test_bot_clip_stands_in_when_baidu_knew_nothing(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    rows = {**{fingerprint(str(p)): [("非植物", 0.95)] for p in photos[:3]}, **{fingerprint(str(p)): [("怪名", 0.6)] for p in photos[3:6]}}
    bot = FakeBotAI()
    ctx = make(plantnet=FakePlantNet(quota_left=0), engine=None, baidu=FakeBaidu(rows), botai=bot)
    bid, _ = run(ctx, folder, use_bioclip=False, botclip_mode="fallback")
    gs = groups(ctx, bid)
    assert [g["status"]["botclip"] for g in gs] == ["done", "done", "skipped", "skipped"] and all(g["candidates"] for g in gs) and len(bot.calls) == 4


def test_used_up_but_no_group_waits_for_it(make, folder):
    bd = FakeBaidu(left=7)
    ctx = make(plantnet=FakePlantNet(quota_left=0), baidu=bd)
    bid, info = run(ctx, folder)                                                             # the last group makes do with one photo
    assert all(g["status"]["baidu"] == "done" for g in groups(ctx, bid)) and "Pl@ntNet 今日额度已用完" in info["notice"] and "百度的识别次数" not in info["notice"]


def test_the_notice_speaks_of_plantnet_only_when_it_is_missing(make, folder):
    ctx = make(baidu=FakeBaidu(), botai=FakeBotAI(limit=2))
    _bid, info = run(ctx, folder, botclip_mode="all")
    assert "Bot.CLIP 今日额度已用完" in info["notice"] and "补上 Pl@ntNet" not in info["notice"]


def test_only_baidu(make, folder):
    ctx = make(plantnet=FakePlantNet(configured=False), baidu=FakeBaidu(), botai=FakeBotAI(configured=False), engine=None)
    seen = ctx.runner.preview(str(folder))
    assert seen["baidu"] == {"calls": 8, "configured": True} and any("现在只有百度可用" in w for w in seen["warnings"])
    bid, _ = run(ctx, folder, project="none", use_bioclip=False)
    assert [g["confidence"] for g in groups(ctx, bid)] == ["中"] * 4 and groups(ctx, bid)[0]["candidates"][0]["cn_source"] == "baidu"
    with pytest.raises(AssertionError):                                             # nothing else to identify with
        run(ctx, folder, project="none", use_bioclip=False, use_baidu=False, refresh=True)


def test_agreement_without_bioclip_is_high(make, folder):
    ctx = make(baidu=FakeBaidu(), engine=None)
    bid, _ = run(ctx, folder, use_bioclip=False)
    assert [(g["confidence"], g["calibrated"]) for g in groups(ctx, bid)] == [("高", True)] * 4


def test_a_name_without_a_scientific_one_keeps_its_place(make, folder):
    from florasort.imaging import fingerprint
    photos = sorted(folder.glob("*.jpg"))
    sci = PLANTS[0][0]
    rows = [("怪名字", 0.6), ("真名字", 0.3, sci), ("又一个", 0.05)]
    ctx = make(plantnet=FakePlantNet(configured=False), baidu=FakeBaidu({fingerprint(str(p)): rows for p in photos[:3]}), latin=FakeLatin(offline=["怪名字"]))
    bid, info = run(ctx, folder)
    g = groups(ctx, bid)[0]
    top = g["candidates"][0]
    assert top["sci"] == sci and top["evidence"]["百度"] == {"p": 0.3, "rank": 2} and g["baidu"]["no_latin"] == [["怪名字", 0.6], ["又一个", 0.05]]
    assert g["confidence"] != "高" and all("cn:" not in json.dumps(c, ensure_ascii=False) for c in g["candidates"])      # the first name was another one
    assert g["sources"]["百度"] == [[0, 0.3]] and sum(c["share"] for c in g["candidates"]) < 0.8
    assert any("Wikidata" in w and "怪名字" in w and "又一个" not in w for w in info["warnings"])
    # found the next time, without another call
    ctx.latin.names, ctx.latin.offline, n = {"怪名字": "Ficus pumila"}, set(), len(ctx.baidu.calls)
    run(ctx, folder, refresh=True)
    g = groups(ctx, bid)[0]
    assert g["baidu"]["no_latin"] == [["又一个", 0.05]] and len(ctx.baidu.calls) == n
    ctx.latin.names["又一个"] = "Ficus variegata"
    run(ctx, folder, refresh=True)
    assert "no_latin" not in groups(ctx, bid)[0]["baidu"]


def test_own_names_come_before_looked_up_ones(make, folder):
    from florasort.imaging import fingerprint
    rows = [("我叫它", 0.9)]
    lists = FakeChecklists({"mine": ("我的", ["Ficus pumila"], {"Ficus pumila": "我叫它"})})
    lists.cn_names = lambda: {"Ficus pumila": "我叫它"}
    ctx = make(plantnet=FakePlantNet(configured=False), baidu=FakeBaidu({fingerprint(str(p)): rows for p in folder.glob("*.jpg")}),
               latin=FakeLatin({"我叫它": "Ficus variegata"}), checklists=lists)
    bid, _ = run(ctx, folder)
    c = next(c for c in groups(ctx, bid)[0]["candidates"] if "百度" in c["evidence"])
    assert c["sci"] == "Ficus pumila"


def test_chinese_name_of_baidu_before_a_converted_one(make, folder):
    from florasort.pipeline import Identifier
    ctx = make()
    ident = Identifier(ctx, str(folder), BatchOptions(), None, None, None, None, ctx.paths.root)
    name = lambda common, bd: ident._chinese_name("Ficus hirta", ["Ficus hirta"], {"Ficus hirta": common}, {}, {"Ficus hirta": bd} if bd else {})
    assert name(["粗叶榕"], "掌叶榕") == ("粗叶榕", "plantnet") and name(["裏白懸鉤子"], "粗叶悬钩子") == ("粗叶悬钩子", "baidu")
    assert name([], "粗叶榕") == ("粗叶榕", "baidu") and name(["hairy fig"], "粗叶榕") == ("粗叶榕", "baidu")
    assert name(["裏白懸鉤子"], "")[1] == "plantnet" and "Ficus hirta" in ident.converted


def test_the_answer_stays_when_the_key_or_the_switch_is_gone(make, folder):
    pn, bd = FakePlantNet(quota_left=0), FakeBaidu()
    ctx = make(plantnet=pn, baidu=bd)
    bid, _ = run(ctx, folder)
    pn.refill()
    bd._configured = False
    run(ctx, folder, retry=["plantnet"])
    assert all(g["status"]["baidu"] == "done" and "百度" in g["candidates"][0]["evidence"] for g in groups(ctx, bid))
    bd._configured = True
    run(ctx, folder, use_baidu=False)                                               # nothing to do: nothing changes
    run(ctx, folder, use_baidu=False, refresh=True)                                 # identified anew without it
    assert all("baidu" not in g["status"] and "百度" not in g["candidates"][0]["evidence"] for g in groups(ctx, bid)) and len(bd.calls) == 8


def test_a_group_whose_photos_changed(make, folder):
    bd = FakeBaidu()
    ctx = make(baidu=bd)
    bid, _ = run(ctx, folder)
    g = groups(ctx, bid)[0]
    d = ctx.batches.dir(bid)
    mover.aside_photo(d, 1, g["photos"][0]["path"])
    n = len(bd.calls)
    run(ctx, folder, changed=True)
    g1 = groups(ctx, bid)[0]
    assert g1["status"]["baidu"] == "done" and len(bd.calls) == n                   # the other photo's answer is enough
    mover.aside_photo(d, 1, g["photos"][1]["path"])
    run(ctx, folder, changed=True)
    assert bd.calls[n:] == [g["photos"][2]["fp"]]                                   # none of its photos had been asked about


def test_old_group_without_baidu_is_asked_when_identified_anew(make, folder):
    bd = FakeBaidu(configured=False)
    ctx = make(baidu=bd)
    bid, _ = run(ctx, folder)
    bd._configured = True                                                           # the keys were filled in since
    run(ctx, folder)
    assert not bd.calls
    run(ctx, folder, refresh=True)
    assert len(bd.calls) == 8 and all(g["status"]["baidu"] == "done" for g in groups(ctx, bid))


def test_cancel_while_waiting(make, folder):
    ctx = make(baidu=FakeBaidu(delay=1.5))
    bid, job = ctx.runner.start(str(folder), BatchOptions())
    import time
    end = time.monotonic() + 20
    while not ctx.baidu.calls and time.monotonic() < end:
        time.sleep(0.02)
    ctx.jobs.cancel(job.id)
    t = time.monotonic()
    assert job.wait(10) and job.to_dict()["state"] == "cancelled" and time.monotonic() - t < 5
    n = len(ctx.baidu.calls)
    time.sleep(2)
    assert n <= 2 and len(ctx.baidu.calls) == n                                     # only what was under way
    ctx.baidu.delay = 0
    run(ctx, folder)
    assert len(ctx.baidu.calls) == len(set(ctx.baidu.calls)) == 8


# ==================================================================================== record, API, command line
def test_answers_travel_with_the_record(make, folder):
    a, b = make("a", baidu=FakeBaidu()), make("b")
    bid, _ = run(a, folder)
    g = groups(a, bid)[0]
    kept = [{"name": "粗叶榕", "score": 0.8, "text": ""}]
    a.kv.put("baidu", fps(g)[0], kept)
    a.kv.put("baidu", "ab" * 10, kept)                                              # another batch's photo
    path = transfer.export_batch(a.batches, a.kv, bid, folder)
    transfer.import_batch(b.batches, b.kv, folder)
    assert b.kv.items("baidu") == {fps(g)[0]: kept}
    with zipfile.ZipFile(path) as zf:
        assert set(json.loads(zf.read("answers.json"))) == {"plantnet", "baidu"}    # "botclip" only when there is one


def test_names_travel_too(make, folder):
    """The other computer may not reach Wikidata: a name that had its species keeps it."""
    from florasort.imaging import fingerprint
    rows = [("我的花", 0.9)]
    a = make("a", plantnet=FakePlantNet(quota_left=0), baidu=FakeBaidu({fingerprint(str(p)): rows for p in folder.glob("*.jpg")}), latin=FakeLatin({"我的花": "Ficus pumila"}))
    bid, _ = run(a, folder)
    a.kv.put_many("baidu", {f: a.baidu.cached(f) for f in a.baidu.calls})
    transfer.export_batch(a.batches, a.kv, bid, folder)
    b = make("b", baidu=FakeBaidu(configured=False), latin=FakeLatin(offline=["我的花"]))
    transfer.import_batch(b.batches, b.kv, folder)
    b.baidu._cache.update(b.kv.items("baidu"))
    _b, info = run(b, folder, retry=["plantnet"])
    g = groups(b, bid)[0]
    assert g["status"]["plantnet"] == "done" and any(c["sci"] == "Ficus pumila" and "百度" in c["evidence"] for c in g["candidates"]) and not info["warnings"]


@pytest.mark.parametrize("value", [{"no_latin": "x"}, {"no_latin": [["a"]]}, {"no_latin": [[1, 0.5]]}, {"no_latin": [["a", "b"]]}, {"no_latin": [{"cn": "a"}]},
                                   {"fps": [1]}, {"names": {"a": 1}}, {"names": ["a"]}, ["x"]])
def test_a_record_with_odd_names_is_refused(value):
    g = {"id": 1, "photos": [{"path": transfer.ROOT + "\\a.jpg"}]}
    assert transfer._group_ok({**g, "baidu": {"fps": ["ab"], "names": {"甲": "Aus bus"}, "no_latin": [["怪名字", 0.6]]}}) and not transfer._group_ok({**g, "baidu": value})


@pytest.fixture
def server(tmp_path):
    made = []

    def start(**overrides):
        ctx = make_ctx(tmp_path / "home", **overrides)
        made.append(ctx)
        start_server(ctx)
        return LiveServer(ctx)
    yield start
    for ctx in made:
        shutdown(ctx)


def test_keys_over_the_api(server, monkeypatch):
    for k in ("BAIDU_API_KEY", "BAIDU_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    srv_ = Server({"result": []})
    s = server()
    s.ctx.baidu = BaiduClient(s.ctx.secrets, s.ctx.kv, s.ctx.quota, srv_.session.factory, sleep=lambda _s: None)

    def call(method, path, body=None):
        return s.json(method, path, body)[1]
    assert call("GET", "/api/status")["baidu"] == {"configured": False, "enabled": True, "photos": 2, "used": 0, "refused": None}
    assert call("POST", "/api/secrets/baidu_api_key/test", {"value": AK, "secret": SK})["ok"] is True
    assert call("POST", "/api/secrets/baidu_api_key/test", {"value": None})["code"] == "NO_KEY"
    assert call("POST", "/api/secrets/baidu_api_key/test", {"value": AK})["code"] == "NO_KEY"         # no Secret Key yet
    assert call("POST", "/api/secrets/baidu_secret_key/test", {"value": SK})["error"]["code"] == "BAD_INPUT"
    assert call("PUT", "/api/secrets/baidu_secret_key", {"value": SK})["set"] is True
    assert count(s.ctx.quota)[0] == 1
    assert call("PUT", "/api/secrets/baidu_api_key", {"value": AK})["last4"] == AK[-4:]
    assert count(s.ctx.quota)[0] == 1                                                                 # the test just made counts
    assert call("POST", "/api/secrets/baidu_api_key/test", {"value": None})["ok"] is True and call("GET", "/api/status")["baidu"]["configured"] is True
    call("DELETE", "/api/secrets/baidu_api_key")
    call("PUT", "/api/secrets/baidu_api_key", {"value": AK})
    assert count(s.ctx.quota)[0] == 2                                                                 # the same one again
    call("PUT", "/api/secrets/baidu_api_key", {"value": "ANOTHERkey0123456789abcd"})
    assert call("GET", "/api/status")["baidu"]["used"] == 0 and count(s.ctx.quota)[0] == 2           # another account
    text = json.dumps([call("GET", "/api/secrets"), call("GET", "/api/status")])
    assert AK not in text and SK not in text


def test_command_line():
    p = build_parser()
    assert p.parse_args(["identify", "x", "--baidu", "on"]).baidu == "on" and p.parse_args(["identify", "x"]).baidu is None


@pytest.mark.network
def test_real_baidu(tmp_path):
    if not (os.environ.get("BAIDU_API_KEY") and os.environ.get("BAIDU_SECRET_KEY")):
        pytest.skip("BAIDU_API_KEY / BAIDU_SECRET_KEY not set")
    from florasort.net import session_factory
    from florasort.secrets import SecretStore
    c = BaiduClient(SecretStore(tmp_path / "s.json"), KvCache(tmp_path / "c.sqlite"), Quota(tmp_path / "q.json"), session_factory(Config(None)))
    assert c.test_key()["ok"] is True
