"""names.gbif / names.inat / names.resolver with fake HTTP sessions (no network)."""
from __future__ import annotations

import time

import pytest
import requests

from florasort.cache import KvCache
from florasort.config import Config
from florasort.errors import Cancelled
from florasort.names.gbif import Gbif, pick_result
from florasort.names.inat import INat
from florasort.names.resolver import NameResolver
from florasort.names.wcvp import Wcvp, build_db

from test_wcvp import MINI_CSV


class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


class FakeSession:
    """Answers GET by a function of (url, params); records every call."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        out = self.answer(url, params or {})
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, FakeResponse) else FakeResponse(out)


GBIF_DB = {
    "Ficus hirta": {"usageKey": 5, "speciesKey": 5, "genusKey": 50, "genus": "Ficus", "species": "Ficus hirta",
                    "family": "Moraceae", "status": "ACCEPTED", "matchType": "EXACT", "rank": "SPECIES"},
    "Ficus hirtella": {"usageKey": 6, "speciesKey": 5, "genusKey": 50, "genus": "Ficus", "species": "Ficus hirta",
                       "family": "Moraceae", "status": "SYNONYM", "matchType": "EXACT", "rank": "SPECIES"},
    "Ficus": {"usageKey": 50, "genusKey": 50, "genus": "Ficus", "family": "Moraceae", "rank": "GENUS",
              "matchType": "HIGHERRANK"},
}


def gbif_answer(url, params):
    name = params["name"]
    if name == "Boom boom":
        return FakeResponse({}, 500)
    return GBIF_DB.get(name, {"matchType": "NONE"})


@pytest.fixture
def kv(tmp_path):
    k = KvCache(tmp_path / "cache.sqlite")
    yield k
    k.close()


@pytest.fixture
def wcvp(tmp_path):
    src = tmp_path / "wcvp_names.csv"
    src.write_text(MINI_CSV, encoding="utf-8")
    build_db(src, tmp_path / "wcvp.sqlite")
    w = Wcvp(tmp_path / "wcvp.sqlite")
    yield w
    w.close()


# -- GBIF ---------------------------------------------------------------------------------------------
def test_pick_result_alternatives():
    """Legacy names._query: a higher-rank answer falls back to the best exact-name species alternative."""
    j = {"rank": "GENUS", "usageKey": 1, "alternatives": [
        {"canonicalName": "Quisqualis indica", "rank": "SPECIES", "status": "SYNONYM", "species": "Combretum indicum",
         "speciesKey": 11, "confidence": 90},
        {"canonicalName": "Quisqualis indica", "rank": "SPECIES", "status": "SYNONYM", "species": "Quisqualis malabarica",
         "speciesKey": 12, "confidence": 95},
        {"canonicalName": "Quisqualis indica", "rank": "SPECIES", "status": "ACCEPTED", "species": "Quisqualis indica",
         "speciesKey": 13, "confidence": 10},
        {"canonicalName": "Quisqualis", "rank": "GENUS", "status": "ACCEPTED", "species": None}]}
    assert pick_result("Quisqualis indica", j)["speciesKey"] == 13           # accepted first
    j["alternatives"][2].update(status="DOUBTFUL", species="Quisqualis sinensis")
    assert pick_result("Quisqualis indica", j)["speciesKey"] == 11            # then same epithet stem
    assert set(pick_result("Quisqualis indica", j)) == {"usageKey", "speciesKey", "genusKey", "genus", "species",
                                                        "family", "status", "matchType", "rank"}
    assert pick_result("Other name", j)["usageKey"] == 1                       # no exact alternative


def test_gbif_caches_answers_not_errors(kv):
    s = FakeSession(gbif_answer)
    g = Gbif(kv, lambda: s, online=True)
    assert g.match("Ficus hirta")["speciesKey"] == 5
    assert g.match("Ficus hirta")["speciesKey"] == 5
    assert len(s.calls) == 1 and s.calls[0][1] == {"name": "Ficus hirta", "kingdom": "Plantae", "verbose": "true"}
    assert kv.get("gbif", "Ficus hirta")["species"] == "Ficus hirta"
    assert "error" in g.match("Boom boom")
    assert kv.get("gbif", "Boom boom") is None
    # a new client reads the cache, offline
    g2 = Gbif(kv, lambda: FakeSession(lambda u, p: AssertionError("no request expected")), online=False)
    assert g2.match("Ficus hirta")["speciesKey"] == 5
    assert "error" in g2.match("Ficus hirtella")
    assert Gbif.species_key(g.match("Ficus")) is None


def test_gbif_backoff_after_connection_error(kv):
    s = FakeSession(lambda u, p: requests.ConnectionError("down"))
    g = Gbif(kv, lambda: s, online=True)
    assert "error" in g.match("Ficus hirta")
    assert "error" in g.match("Ficus pumila")
    assert len(s.calls) == 1        # no second request during the back-off


def test_gbif_match_many(kv):
    s = FakeSession(gbif_answer)
    g = Gbif(kv, lambda: s, online=True)
    out = g.match_many(["Ficus hirta", "Ficus hirtella", "", "Ficus hirta", "Ficus"])
    assert list(out) == ["Ficus hirta", "Ficus hirtella", "Ficus"]
    assert out["Ficus hirtella"]["species"] == "Ficus hirta"
    n = len(s.calls)
    g.match_many(["Ficus hirta", "Ficus hirtella"])
    assert len(s.calls) == n


class RecJob:
    """Records stages / progress; raises Cancelled once `cancel_after` progress reports came in."""

    def __init__(self, cancel_after=None):
        self.stages, self.done, self.cancel_after = [], [], cancel_after

    def stage(self, key, label, total=None):
        self.stages.append((key, total))

    def progress(self, done=None, **_kw):
        if done is not None:
            self.done.append(done)

    def check(self):
        if self.cancel_after is not None and len(self.done) >= self.cancel_after:
            raise Cancelled("任务已取消")

    def warn(self, msg):
        pass


def test_gbif_match_many_reports_progress_and_stops_on_cancel(kv):
    s = FakeSession(gbif_answer)
    g = Gbif(kv, lambda: s, online=True)
    job = RecJob()
    out = g.match_many([f"Ficus n{i:02d}" for i in range(40)], workers=4, job=job)
    assert len(out) == 40 and job.done[-1] == 40 and job.done == sorted(job.done)
    assert g.missing(["Ficus n01", "Ficus new", " ", "Ficus new"]) == ["Ficus new"]

    def slow(u, p):
        time.sleep(0.05)
        return gbif_answer(u, p)

    s2 = FakeSession(slow)
    g2 = Gbif(kv, lambda: s2, online=True)
    with pytest.raises(Cancelled):
        g2.match_many([f"Ficus m{i:02d}" for i in range(80)], workers=2, job=RecJob(cancel_after=1))
    time.sleep(0.3)                     # requests already sent finish; the queued ones never start
    assert len(s2.calls) < 20


# -- iNaturalist ----------------------------------------------------------------------------------------
def inat_answer(url, params):
    if url.endswith("/taxa"):
        q = params["q"]
        if q == "Ficus hirta":
            return {"results": [{"name": "Ficus hirta", "preferred_common_name": "粗叶榕"}]}
        if q == "Moraceae":
            return {"results": [{"name": "Moraceae", "preferred_common_name": "桑科", "rank": "family"}]}
        if q == "Ficus pumila":
            return {"results": [{"name": "Ficus pumila", "preferred_common_name": "Creeping Fig"}]}
        return {"results": []}
    if url.endswith("/observations/species_counts"):
        if params["page"] == 1:
            return {"total_results": 3, "per_page": 2, "results": [
                {"count": 9, "taxon": {"name": "Ficus hirta", "rank": "species", "preferred_common_name": "粗叶榕"}},
                {"count": 4, "taxon": {"name": "Ficus", "rank": "genus"}}]}
        return {"total_results": 3, "per_page": 2, "results": [
            {"count": 2, "taxon": {"name": "Ficus pumila", "rank": "species", "preferred_common_name": "Creeping Fig"}}]}
    raise AssertionError(url)


def test_inat_chinese_name_cached_and_rate_limited(kv):
    s = FakeSession(inat_answer)
    i = INat(kv, lambda: s, enabled=True, min_interval=0.2)
    t0 = time.monotonic()
    assert i.chinese_name("Ficus hirta") == "粗叶榕"
    assert i.chinese_name("Ficus pumila") == ""            # English only: no Chinese name
    assert i.chinese_name("Moraceae", rank="family") == "桑科"
    assert time.monotonic() - t0 >= 0.38                    # three requests, >= 0.2 s apart
    assert s.calls[0][1]["locale"] == "zh-CN" and s.calls[2][1]["rank"] == "family"
    assert i.chinese_name("Ficus hirta") == "粗叶榕" and i.chinese_name("Ficus pumila") == ""
    assert len(s.calls) == 3
    assert kv.get("inat_zh", "Ficus pumila") == ""
    off = INat(kv, lambda: FakeSession(lambda u, p: AssertionError("no request")), enabled=False)
    assert off.chinese_name("Ficus hirta") == "粗叶榕" and off.chinese_name("Abelia chinensis") == ""


def test_inat_error_not_cached(kv):
    i = INat(kv, lambda: FakeSession(lambda u, p: FakeResponse({}, 503)), enabled=True, min_interval=0)
    assert i.chinese_name("Ficus hirta") == ""
    assert i.cached("Ficus hirta") is None


def test_inat_species_counts_pages(kv):
    s = FakeSession(inat_answer)
    i = INat(kv, lambda: s, enabled=True, min_interval=0)
    rows = i.species_counts(22.5, 114.5, 20)
    assert rows == [{"sci": "Ficus hirta", "cn": "粗叶榕", "count": 9, "rank": "species"},
                    {"sci": "Ficus pumila", "cn": "", "count": 2, "rank": "species"}]
    assert [c[1]["page"] for c in s.calls] == [1, 2]
    assert s.calls[0][1]["radius"] == 20 and s.calls[0][1]["quality_grade"] == "research"


# -- resolver ---------------------------------------------------------------------------------------------
class FakeBotAI:
    def __init__(self, records, configured=True):
        self.records, self._configured, self.calls = records, configured, []

    def configured(self):
        return self._configured

    def taxon_match(self, names, batch=200):
        self.calls.append(list(names))
        return {n: self.records[n] for n in names if n in self.records}


def test_prefetch_with_a_job_asks_only_uncached_names(wcvp, kv):
    s = FakeSession(gbif_answer)
    r = make_resolver(wcvp, kv, gbif_session=s)
    r.gbif.match("Ficus hirta")
    job = RecJob()
    got = r.prefetch(["Ficus hirta", "Ficus hirtella", "Ficus", " ", "Ficus"], job=job, stage=("gbif", "GBIF"))
    assert got == {"names": 3, "queried": 2, "failed": 0}
    assert job.stages == [("gbif", 2)] and job.done[-1] == 2
    job = RecJob()
    assert r.prefetch(["Ficus hirtella", "Ficus"], job=job, stage=("gbif", "GBIF"))["queried"] == 0
    assert job.stages == []             # all cached: no stage at all
    assert r.prefetch(["Boom boom", "Ficus nova"]) == {"names": 2, "queried": 2, "failed": 1}
    assert r.gbif_todo(["Ficus hirta", "Boom boom", "Ficus novissima"]) == ["Boom boom", "Ficus novissima"]
    r.gbif._online = False
    assert r.gbif_todo(["Ficus novissima"]) == []
    assert r.prefetch(["Ficus novissima"], job=RecJob(), stage=("gbif", "GBIF"))["queried"] == 0
    with pytest.raises(Cancelled):      # a cancel is never swallowed
        r.gbif._online = True
        r.prefetch([f"Ficus c{i}" for i in range(5)], job=RecJob(cancel_after=0), stage=("gbif", "GBIF"))


def make_resolver(wcvp, kv, gbif_session=None, inat_session=None, botai=None, config=None, family_zh=None):
    gbif = Gbif(kv, lambda: gbif_session or FakeSession(gbif_answer), online=True)
    inat = INat(kv, lambda: inat_session or FakeSession(inat_answer), enabled=True, min_interval=0)
    return NameResolver(wcvp, gbif, inat, kv, family_zh if family_zh is not None else {"Fooaceae": "甲科"},
                        botai=botai, config=config)


def test_accepted_wcvp_then_gbif(wcvp, kv):
    r = make_resolver(wcvp, kv)
    assert r.accepted("Bar minor") == {"name": "Foo alba", "family": "Fooaceae", "genus": "Foo", "source": "WCVP"}
    assert r.accepted("Ficus hirtella") == {"name": "Ficus hirta", "family": "Moraceae", "genus": "Ficus",
                                            "source": "GBIF"}
    assert r.accepted("Nonexistent plant") == {"name": "Nonexistent plant", "family": "", "genus": "Nonexistent",
                                               "source": ""}
    assert r.accepted("Ficus")["source"] == ""               # genus-only match is not a species


def test_species_keys(wcvp, kv):
    s = FakeSession(gbif_answer)
    r = make_resolver(wcvp, kv, gbif_session=s)
    # WCVP synonyms share the accepted id
    assert r.canonical_key("Bar minor") == r.canonical_key("Foo alba") == "w:10"
    assert len(s.calls) == 0                                  # WCVP-known names never ask GBIF
    assert r.canonical_key("Ficus hirtella") == r.canonical_key("Ficus hirta") == "g:5"
    assert r.same_species_keys("Ficus hirta") == {"g:5"}
    assert r.same_species_keys("Unknown thing") == {"n:Unknown thing"}
    assert r.canonical_key("Unknown thing") == "n:Unknown thing"
    assert "n:Foo" in r.genus_keys("Bar minor") and "n:Bar" in r.genus_keys("Bar minor")
    assert "g:50" in r.genus_keys("Ficus hirta")


def test_a_name_wcvp_does_not_list_counts_as_the_species_gbif_takes_it_for(wcvp, kv):
    """"Laurocerasus phaeosticta" (not in WCVP) and "Prunus phaeosticta" were two candidates for one plant."""
    old = {"rank": "SPECIES", "status": "SYNONYM", "species": "Bar minor", "speciesKey": 77, "usageKey": 78, "matchType": "EXACT",
           "canonicalName": "Oldgenus minor", "genus": "Bar", "genusKey": 79, "family": "Otheraceae"}
    s = FakeSession(lambda url, params: old if params["name"] == "Oldgenus minor" else {"matchType": "NONE"})
    r = make_resolver(wcvp, kv, gbif_session=s)
    assert r.canonical_key("Oldgenus minor") == r.canonical_key("Foo alba") == "w:10"
    assert r.same_species_keys("Oldgenus minor") == {"w:10", "g:77"}
    assert r.accepted("Oldgenus minor") == {"name": "Foo alba", "family": "Fooaceae", "genus": "Foo", "source": "WCVP"}
    assert not r.in_wcvp("Oldgenus minor")


def test_prefetch_unknown_only(wcvp, kv):
    s = FakeSession(gbif_answer)
    r = make_resolver(wcvp, kv, gbif_session=s)
    r.prefetch(["Foo alba", "Bar minor", "Ficus hirta", "Ficus hirtella"], unknown_only=True)
    assert sorted(c[1]["name"] for c in s.calls) == ["Ficus hirta", "Ficus hirtella"]


def test_chinese_family(wcvp, kv):
    s = FakeSession(inat_answer)
    r = make_resolver(wcvp, kv, inat_session=s)
    assert r.chinese_family("Fooaceae") == "甲科" and r.family_cn("Fooaceae") == "甲科"
    assert len(s.calls) == 0
    assert r.chinese_family("Moraceae") == "桑科"            # iNaturalist fallback
    assert r.chinese_family("") == ""


def test_remote_cn_priority(wcvp, kv):
    bot = FakeBotAI({"Ficus hirta": {"拉丁名": "Ficus hirta", "accepted_name": "Ficus hirta", "common_name": "五指毛桃"},
                     "Ficus pumila": {"拉丁名": "Ficus pumila", "common_name": "nan"}})
    s = FakeSession(inat_answer)
    cfg = Config(None)
    r = make_resolver(wcvp, kv, inat_session=s, botai=bot, config=cfg)
    out = r.remote_cn(["Ficus hirta", "Ficus pumila", "Moraceae"], budget=5)
    assert out["Ficus hirta"] == ("五指毛桃", "taxonclean")     # TaxonClean before iNaturalist
    assert "Ficus pumila" not in out                            # "nan" is no name; iNat has none either
    assert out["Moraceae"] == ("桑科", "inat")
    assert kv.get("taxonclean", "Ficus hirta")["common_name"] == "五指毛桃"
    # second call: all from caches, no new requests
    n_bot, n_inat = len(bot.calls), len(s.calls)
    assert r.chinese_name("Ficus hirta") == ("五指毛桃", "taxonclean")
    assert r.remote_cn(["Moraceae"], budget=0) == {"Moraceae": ("桑科", "inat")}
    assert (len(bot.calls), len(s.calls)) == (n_bot, n_inat)


def test_remote_cn_taxonclean_disabled_and_budget(wcvp, kv):
    bot = FakeBotAI({"Ficus hirta": {"common_name": "五指毛桃"}})
    cfg = Config(None)
    cfg.update({"botai": {"taxonclean": False}})
    s = FakeSession(inat_answer)
    r = make_resolver(wcvp, kv, inat_session=s, botai=bot, config=cfg)
    assert r.remote_cn(["Ficus hirta"], budget=0) == {}
    assert bot.calls == [] and s.calls == []
    assert r.remote_cn(["Ficus hirta"], budget=1) == {"Ficus hirta": ("粗叶榕", "inat")}
    no_key = make_resolver(wcvp, kv, botai=FakeBotAI({}, configured=False))
    assert not no_key.taxonclean_enabled()


def test_remote_cn_hands_negative_cache_back_to_botai(wcvp, kv):
    """BotAIClient stores {"_unmatched": date} for names TaxonClean does not know and decides when
    that expires; the resolver must not treat the marker as an answer."""
    kv.put("taxonclean", "Ficus hirta", {"_unmatched": "2000-01-01"})
    bot = FakeBotAI({"Ficus hirta": {"common_name": "粗叶榕"}})
    r = make_resolver(wcvp, kv, botai=bot, config=Config(None))
    assert r.remote_cn(["Ficus hirta"], budget=0) == {"Ficus hirta": ("粗叶榕", "taxonclean")}
    assert bot.calls == [["Ficus hirta"]]
    # a name TaxonClean has no answer for is not asked again in this session
    assert r.remote_cn(["Ficus pumila"], budget=0) == {}
    assert r.remote_cn(["Ficus pumila"], budget=0) == {}
    assert bot.calls == [["Ficus hirta"], ["Ficus pumila"]]


def test_attach_config_follows_settings(wcvp, kv):
    s = FakeSession(gbif_answer)
    cfg = Config(None)
    r = make_resolver(wcvp, kv, gbif_session=s, config=cfg)
    cfg.update({"names": {"gbif_online": False}})
    assert r.accepted("Ficus hirtella")["source"] == ""
    assert s.calls == []
    cfg.update({"names": {"gbif_online": True}})
    assert r.accepted("Ficus hirtella")["source"] == "GBIF"


def test_resolver_tolerates_missing_components(kv):
    r = NameResolver(None, None, None, kv, {})
    assert r.accepted("Ficus hirta") == {"name": "Ficus hirta", "family": "", "genus": "Ficus", "source": ""}
    assert r.canonical_key("Ficus hirta") == "n:Ficus hirta"
    assert r.chinese_family("Moraceae") == ""
    assert r.remote_cn(["Ficus hirta"], budget=3) == {}


# -- real services (no key needed; run with PBI_RUN_NETWORK=1) -----------------------------------------
@pytest.mark.network
def test_real_gbif_and_inat(kv):
    from florasort.config import Config as _Config
    from florasort.net import session

    cfg = _Config(None)
    g = Gbif(kv, lambda: session(cfg), online=True)
    m = g.match("Schefflera heptaphylla")
    assert "error" not in m, m
    assert m["rank"] in ("SPECIES", "VARIETY", "SUBSPECIES", "FORM") and m["speciesKey"]
    q = g.match("Quisqualis indica")                  # ambiguous: species alternative picked
    assert q.get("rank") == "SPECIES", q
    i = INat(kv, lambda: session(cfg), enabled=True)
    assert i.chinese_name("Moraceae", rank="family") == "桑科"
    assert i.chinese_name("Rhodomyrtus tomentosa")      # some zh-CN name exists


def test_taxonclean_keeps_the_batches_answered_before_a_failure(wcvp, kv):
    """200 names a request; the service refused the second one: the first 200 answers still count,
    and the names it never answered are asked again later in the same session."""
    from florasort.errors import QuotaExhausted

    class Bot:
        ok = 1

        def __init__(self):
            self.asked = []

        def configured(self):
            return True

        def taxon_match(self, names, batch=2):
            out = {}
            for i in range(0, len(names), batch):
                chunk = names[i:i + batch]
                self.asked.append(chunk)
                if len(self.asked) > self.ok:
                    raise QuotaExhausted("BotAI 拒绝了请求：处理文件数已达上限", code="BOTAI_LIMIT")
                got = {n: {"common_name": "名" + str(names.index(n))} for n in chunk}
                kv.put_many("taxonclean", got)               # as BotAIClient does after every request
                out.update(got)
            return out
    bot = Bot()
    r = make_resolver(wcvp, kv, botai=bot)
    names = ["Zzz aaa", "Yyy bbb", "Xxx ccc", "Www ddd"]
    got = r.remote_cn(names, budget=0)
    assert got == {"Zzz aaa": ("名0", "taxonclean"), "Yyy bbb": ("名1", "taxonclean")}
    assert "上限" in r.taxonclean_error
    bot.ok = 99
    assert set(r.remote_cn(names, budget=0)) == set(names) and bot.asked[-1] == ["Xxx ccc", "Www ddd"]


def test_hybrids_are_found_without_their_sign(kv):
    class W:
        def __bool__(self):
            return True

        def lookup(self, name):
            return {"id": "9", "name": "Citrus × aurantium", "family": "Rutaceae", "genus": "Citrus"} if name == "Citrus × sinensis" else None
    r = make_resolver(W(), kv)
    assert r.accepted("Citrus sinensis")["name"] == "Citrus × aurantium" and r.canonical_key("Citrus sinensis") == "w:9"


def test_names_known_to_be_missing_do_not_use_up_the_lookups(wcvp, kv):
    s = FakeSession(inat_answer)
    r = make_resolver(wcvp, kv, inat_session=s)
    kv.put("inat_zh", "Zzz aaa", "")
    kv.put("inat_zh", "Yyy bbb", "")
    r.remote_cn(["Zzz aaa", "Yyy bbb", "Xxx ccc"], budget=1)
    assert [c[1]["q"] for c in s.calls] == ["Xxx ccc"]


def test_find_species_while_typing(kv, wcvp):
    """The review page's "其他" field: known Chinese names first, WCVP for the rest."""
    kv.put_many("inat_zh", {"Foo alba": "白福", "Foo nigra": "", "Erythroxylum sinense": "东方古柯"})
    kv.put_many("taxonclean", {"Bar minor": {"common_name": "小白福"}, "Yyy bbb": {"common_name": "nan"}})
    r = make_resolver(wcvp, kv)
    extra = {"Erythroxylum austroguangdongense": "南粤古柯"}
    assert r.find("古柯", extra) == [{"sci": "Erythroxylum sinense", "cn": "东方古柯"}, {"sci": "Erythroxylum austroguangdongense", "cn": "南粤古柯"}] \
        or [x["cn"] for x in r.find("古柯", extra)] == ["南粤古柯", "东方古柯"]
    assert [x["cn"] for x in r.find("白福")] == ["白福", "小白福"]            # names that begin with it first
    assert r.find("ery aus", extra) == [{"sci": "Erythroxylum austroguangdongense", "cn": "南粤古柯"}]
    got = r.find("foo ")
    assert got[0] == {"sci": "Foo alba", "cn": "白福"} and {"sci": "Foo nigra", "cn": ""} in got and all(len(x["sci"].split()) == 2 for x in got)
    assert r.find("") == [] and r.find("f") == [] and r.find("zzz") == [] and len(r.find("foo", limit=2)) == 2


def test_find_a_chinese_name_online(wcvp, kv):
    def answer(url, params):
        assert url.endswith("/taxa/autocomplete")
        if params["q"] == "断网":
            return requests.ConnectionError("offline")
        return {"results": [] if params["q"] == "没有" else [
            {"name": "Foo", "rank": "genus", "preferred_common_name": "血桐属"},
            {"name": "Qux major", "rank": "species", "preferred_common_name": "小血桐", "matched_term": "小血桐"},
            {"name": "Foo alba", "rank": "species", "preferred_common_name": "象耳", "matched_term": "血桐"},
            {"name": "Foo alba rosea", "rank": "variety", "preferred_common_name": "血桐"},
            {"name": "Zzz aaa", "rank": "species", "preferred_common_name": "別的"}]}
    s = FakeSession(answer)
    r = make_resolver(wcvp, kv, inat_session=s)
    got = r.find_online("血桐")
    assert got[0] == {"sci": r.accepted("Foo alba")["name"], "cn": "血桐"} and [x["cn"] for x in got] == ["血桐", "小血桐"]
    assert r.find_online("血桐") == got and len(s.calls) == 1                 # from the cache
    assert r.find_online("没有") == r.find_online("没有") == [] and len(s.calls) == 2
    assert r.find_online("桐") == r.find_online("Foo") == [] and len(s.calls) == 2
    with pytest.raises(requests.ConnectionError):
        r.find_online("断网")
    r.inat._enabled = False
    assert r.find_online("别的") == [] and r.find_online("血桐") == got and len(s.calls) == 3


def test_find_hybrids_upper_case_and_same_chinese_names(tmp_path, kv):
    path = tmp_path / "w.sqlite"
    csv = tmp_path / "w.csv"
    csv.write_text(MINI_CSV.rstrip("\n") + "\n901|Species|Accepted|Rutaceae|Citrus|aurantium|Citrus × aurantium|901||1|\n"
                   "902|Species|Accepted|Rutaceae|Citrus|medica|Citrus medica|902||1|\n", encoding="utf-8")
    build_db(csv, path)
    r = make_resolver(Wcvp(path), kv)
    for text in ("Citrus × aur", "citrus aurantium", "CITRUS AUR", "Citrus x aur", "cit aur"):
        assert r.find(text) == [{"sci": "Citrus × aurantium", "cn": ""}], text
    assert {x["sci"] for x in r.find("CITRUS")} == {"Citrus × aurantium", "Citrus medica", "Citrus sp."}
    assert r.find("%") == [] and r.find("ci%") == [] and r.find("Citrus med_ca") == []
    kv.put_many("inat_zh", {"Hypnaceae": "灰藓科"})                                      # a family is no species
    assert r.find("藓") == [] and r.find("hypn") == []
    both = {"Syzygium buxifolium": "赤楠", "Eurya chinensis": "赤楠", "Syzygium grijsii": "轮叶赤楠"}
    assert [x["sci"] for x in r.find("赤楠", both)] == ["Eurya chinensis", "Syzygium buxifolium", "Syzygium grijsii"]


def test_find_tidies_names_and_joins_synonyms(tmp_path, kv):
    path, csv = tmp_path / "w.sqlite", tmp_path / "w.csv"
    csv.write_text(MINI_CSV.rstrip("\n") + "\n911|Species|Accepted|Araliaceae|× Fatshedera|lizei|× Fatshedera lizei|911||1|\n", encoding="utf-8")
    build_db(csv, path)
    r = make_resolver(Wcvp(path), kv)
    kv.put_many("inat_zh", {"Aidia cochinchinensis": "茜樹、越南香楠", "Acer davidii": "青榨槭(蛇皮枫)", "Foo alba": "白福"})
    assert r.find("茜树") == [{"sci": "Aidia cochinchinensis", "cn": "茜树"}] and r.find("青榨槭")[0]["cn"] == "青榨槭"
    # the checklist has the species under its old name: one entry, the user's own
    assert r.find("白福", {"Bar minor": "白福"}) == [{"sci": "Bar minor", "cn": "白福", "accepted": "Foo alba"}]
    for text in ("fatsh liz", "× Fatshedera", "Fatshedera lizei"):
        assert r.find(text) == [{"sci": "× Fatshedera lizei", "cn": ""}], text


def test_a_plant_named_only_to_its_genus(wcvp, kv):
    r = make_resolver(wcvp, kv)
    assert r.accepted("Foo sp.") == {"name": "Foo sp.", "family": "Fooaceae", "genus": "Foo", "source": "WCVP"}
    assert r.accepted("Foo sp. 1")["name"] == "Foo sp. 1"
    # never one of its species, and "sp. 1" is not "sp. 2"
    keys = {t: r.same_species_keys(t) for t in ("Foo sp.", "Foo sp. 1", "Foo sp. 2", "Foo alba")}
    assert all(not a & b for t, a in keys.items() for u, b in keys.items() if t != u)
    hits = r.find("foo")
    assert hits[-1]["sci"] == "Foo sp." and hits[-1]["genus"] is True and not any(h.get("genus") for h in hits[:-1])
    assert r.find("foo sp.")[-1]["sci"] == "Foo sp." and len(r.find("foo", limit=2)) == 2
    assert not any(h.get("genus") for t in ("zzz", "foo alba", "fo") for h in r.find(t))


def test_chinese_genus_asks_for_a_plant_genus(wcvp, kv):
    """Ficus is a genus of snails too."""
    s = FakeSession(lambda url, params: {"results": [{"name": params["q"], "preferred_common_name": "榕属", "rank": "genus"}]})
    r = make_resolver(wcvp, kv, inat_session=s)
    assert r.chinese_genus("Ficus") == "榕属"
    q = s.calls[0][1]
    assert q["q"] == "Ficus" and q["rank"] == "genus" and str(q["taxon_id"]) == "47126"
