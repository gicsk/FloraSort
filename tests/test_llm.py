"""sources/llm.py (LLM review) with a fake agy process and a fake HTTP session: prompt, photo
re-encoding, answer parsing, cache, error mapping, key / provider checks, and the HTTP endpoints."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import requests
from PIL import Image

from fakes import make_jpeg
from florasort.cache import KvCache
from florasort.config import Config
from florasort.errors import BadInput, NoKey, PbiError
from florasort.llm_vendors import KEY_NAMES, VENDORS, clean_base_url, clean_model
from florasort.sources import llm as llm_mod
from florasort.sources.llm import LlmClient, build_prompt, parse_answer, pick_photos

KEY = "AQ.fake-gemini-key-0123456789"
AGY, GEMINI = (VENDORS[k].default_model for k in ("agy", "gemini"))
CANDS = [{"sci": "Ficus hirta", "cn": "粗叶榕"}, {"sci": "Ficus pumila", "cn": "薜荔"}, {"sci": "Ficus variegata", "cn": ""}]


class Secrets:
    def __init__(self, **values):
        self.values = values

    def get(self, name):
        return self.values.get(name, "")


@pytest.fixture
def env(tmp_path):
    kv = KvCache(tmp_path / "cache.sqlite")
    cfg = Config(tmp_path / "config.json")
    photos = [str(make_jpeg(tmp_path / f"IMG_{i}.jpg", (40 * i, 120, 60), taken="2021:08:30 10:00:0%d" % i,
                            gps=(22.31, 111.6), size=(1600, 1200))) for i in range(5)]
    yield kv, cfg, photos, [f"fp{i}" for i in range(5)]
    kv.close()


# -- pure helpers --------------------------------------------------------------------------------------
def test_prompt_and_parse():
    p = build_prompt(3, CANDS, "中国广东")
    assert "拍摄地：中国广东" in p and "1. Ficus hirta 粗叶榕" in p and "3. Ficus variegata" in p
    assert "不要搜索网络" not in p and "下面这 3 张照片" in p
    cli = build_prompt(2, CANDS, "", files=["photo_1.jpg", "photo_2.jpg"])
    assert "photo_1.jpg、photo_2.jpg" in cli and "不要搜索网络" in cli and "拍摄地未注明" in cli
    assert "候选" not in build_prompt(1, [], "")
    a = parse_answer('好的：\n{"species": "Ficus  pumila", "cn": "薜荔", "confidence": 1.7, "reason": "隐头果"}\n')
    assert a == {"species": "Ficus pumila", "cn": "薜荔", "confidence": 1.0, "reason": "隐头果"}
    assert parse_answer('{"species": "Nepenthes x ventrata", "confidence": "?"}')["confidence"] is None
    for bad in ("", "no json", '{"species": "ficus"}', '{"species": 3}', "[1, 2]", '{"species": "Ficus hirta"'):
        assert parse_answer(bad) is None, bad


def test_no_species_is_an_answer_not_a_failure():
    """Real reply to a photo of a dog; "Unknown" must not become a genus, Nonea and Nolina are genera."""
    a = parse_answer('{"species": "无法鉴定", "cn": "无法鉴定", "confidence": 0, "reason": "主体是家犬"}')
    assert a == {"species": "", "cn": "", "confidence": None, "reason": "主体是家犬"}
    for sp in ("Unknown", "None", "N/A", "Unidentifiable", "Not a plant", "未知", ""):
        assert parse_answer(json.dumps({"species": sp, "reason": "r"}))["species"] == "", sp
    for sp in ("Nonea pulla", "Nolina recurvata", "Notelaea longifolia"):
        assert parse_answer(json.dumps({"species": sp}))["species"] == sp
    assert parse_answer('{"species": ""}') is None                       # nothing said at all


def test_pick_photos_spreads_over_the_group():
    paths, fps = [f"p{i}" for i in range(7)], [f"f{i}" for i in range(7)]
    assert pick_photos(paths, fps, 3) == (["p0", "p3", "p6"], ["f0", "f3", "f6"])
    assert pick_photos(paths[:2], fps[:2], 3) == (["p0", "p1"], ["f0", "f1"])
    assert pick_photos(paths, fps, 1) == (["p0"], ["f0"])


# -- Antigravity CLI ------------------------------------------------------------------------------------
class FakeAgy:
    """Stands in for subprocess.run(agy ...): checks the folder it runs in, answers from a script."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def __call__(self, cmd, cwd=None, **kw):
        files = sorted(Path(cwd).iterdir())
        exif = [bool(Image.open(f).getexif()) for f in files]
        sizes = [Image.open(f).size for f in files]
        self.calls.append({"cmd": cmd, "files": [f.name for f in files], "exif": exif, "sizes": sizes,
                           "flags": kw.get("creationflags"), "input": kw.get("input")})
        out = self.outputs.pop(0)
        if isinstance(out, BaseException):
            raise out
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


def agy_json(status="SUCCESS", response="", **extra):
    return "log line\n" + json.dumps({"status": status, "response": response, "usage": {"input_tokens": 9000,
                                      "output_tokens": 100, "thinking_tokens": 800, "total_tokens": 9900}, **extra})


def test_agy_review_runs_in_a_temp_folder_and_caches(env, monkeypatch, tmp_path):
    kv, cfg, photos, fps = env
    cfg.update({"llm": {"provider": "agy", "region": "中国广东"}})
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: r"C:\fake\agy.exe")
    run = FakeAgy(agy_json(response='{"species": "Ficus pumila", "cn": "薜荔", "confidence": 0.8, "reason": "r"}'))
    client = LlmClient(Secrets(), kv, cfg, lambda: None, run=run, sleep=lambda s: None, tmp_root=tmp_path / "t")
    assert client.state() == (True, "") and client.describe() == "Antigravity CLI · " + AGY
    ans = client.review(photos, fps, CANDS)
    assert ans["species"] == "Ficus pumila" and ans["provider"] == "agy" and ans["cached"] is False
    assert ans["usage"]["total_tokens"] == 9900 and ans["usd"] is None
    call = run.calls[0]
    assert call["files"] == ["photo_1.jpg", "photo_2.jpg", "photo_3.jpg"]       # 3 of 5, neutral names
    assert call["exif"] == [False, False, False] and max(max(s) for s in call["sizes"]) <= llm_mod.MAX_SIDE
    cmd = call["cmd"]
    assert cmd[0] == r"C:\fake\agy.exe" and cmd[cmd.index("--model") + 1] == AGY
    assert "不要搜索网络" in cmd[cmd.index("-p") + 1] and "中国广东" in cmd[cmd.index("-p") + 1]
    assert call["flags"] == subprocess.CREATE_NO_WINDOW and call["input"] is None
    assert not list((tmp_path / "t").iterdir())                                  # temp folder removed
    again = client.review(photos, fps, CANDS)
    assert again["cached"] is True and again["species"] == "Ficus pumila" and len(run.calls) == 1
    cfg.update({"llm": {"model": "gemini-4-neon-medium"}})                    # another model: asked again
    run.outputs.append(agy_json(response='{"species": "Ficus hirta"}'))
    assert client.review(photos, fps, CANDS)["species"] == "Ficus hirta" and len(run.calls) == 2


def test_agy_errors(env, monkeypatch):
    kv, cfg, photos, fps = env
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: r"C:\fake\agy.exe")
    eof = agy_json("ERROR", error='Eligibility check failed: Get "https://www.googleapis.com/oauth2/v2/userinfo": EOF')
    ok = agy_json(response='{"species": "Ficus hirta"}')
    run = FakeAgy(eof, ok)                                     # a dropped connection is retried once
    client = LlmClient(Secrets(), kv, cfg, lambda: None, run=run, sleep=lambda s: None)
    assert client.review(photos[:1], fps[:1], CANDS)["species"] == "Ficus hirta" and len(run.calls) == 2
    cases = [((eof, eof), "NETWORK"),
             ((agy_json("ERROR", error="print timeout after 5m0s", finished_reason="print_timeout"),), "LLM_TIMEOUT"),
             ((agy_json("ERROR", error="You have reached the quota limit for this model"),), "LLM_QUOTA"),
             ((agy_json(response="我觉得是榕树"),), "UPSTREAM"),
             ((subprocess.TimeoutExpired("agy", 360),), "LLM_TIMEOUT")]
    for i, (outs, code) in enumerate(cases):
        client = LlmClient(Secrets(), kv, cfg, lambda: None, run=FakeAgy(*outs), sleep=lambda s: None)
        with pytest.raises(PbiError) as ei:
            client.review([photos[i % 5]], [f"agy-case-{i}"], CANDS)       # own fp: never cached
        assert ei.value.code == code, (outs, ei.value)
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: None)
    client = LlmClient(Secrets(), kv, cfg, lambda: None, run=FakeAgy())
    assert client.state()[0] is False
    with pytest.raises(NoKey):
        client.review(photos[4:], fps[4:], CANDS)


def test_agy_test_lists_models(env, monkeypatch):
    kv, cfg, _photos, _fps = env
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: r"C:\fake\agy.exe")
    listing = f"Fetching available models...\n{AGY}\tGemini Helium\nclaude-x\tX\n"
    out = LlmClient(Secrets(), kv, cfg, lambda: None, run=FakeAgy(listing)).test()
    assert out["ok"] and out["models"] == [AGY, "claude-x"]
    cfg.update({"llm": {"model": "gemini-9-nope"}})
    out = LlmClient(Secrets(), kv, cfg, lambda: None, run=FakeAgy(listing)).test()
    assert not out["ok"] and "gemini-9-nope" in out["message"]


# -- Gemini API -----------------------------------------------------------------------------------------
class Resp:
    def __init__(self, status, body=None, html=False):
        self.status_code = status
        self.headers = {"content-type": "text/html" if html else "application/json"}
        self._body = body if body is not None else {}
        self.text = "<html>Error 403 (Forbidden)!!1</html>" if html else json.dumps(self._body)

    def json(self):
        return self._body


class Session:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple] = []

    def post(self, url, json=None, headers=None, timeout=None, proxies=None):
        self.proxies = proxies
        return self._next(("POST", url, json, headers))

    def get(self, url, headers=None, timeout=None, proxies=None):
        self.proxies = proxies
        return self._next(("GET", url, None, headers))

    def _next(self, call):
        self.calls.append(call)
        out = self.responses.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out

    def close(self):
        pass


def gemini_ok(text='{"species": "Ficus variegata", "cn": "杂色榕", "confidence": 0.7, "reason": "老茎生花"}'):
    return Resp(200, {"candidates": [{"content": {"parts": [{"text": "思考…", "thought": True}, {"text": text}]},
                                      "finishReason": "STOP"}],
                      "usageMetadata": {"promptTokenCount": 3570, "candidatesTokenCount": 100,
                                        "thoughtsTokenCount": 900, "totalTokenCount": 4570}})


def test_gemini_review_retries_and_prices(env):
    kv, cfg, photos, fps = env
    cfg.update({"llm": {"provider": "gemini"}})
    s = Session(Resp(403, html=True), requests.exceptions.SSLError("EOF occurred in violation of protocol"),
                Resp(503, {"error": {"message": "overloaded"}}), gemini_ok())
    client = LlmClient(Secrets(gemini_api_key=KEY), kv, cfg, lambda: s, sleep=lambda x: None)
    assert client.state() == (True, "") and client.model == GEMINI
    ans = client.review(photos, fps, CANDS)
    assert ans["species"] == "Ficus variegata" and ans["cn"] == "杂色榕" and len(s.calls) == 4
    assert ans["usd"] == pytest.approx((3570 * 1.5 + 1000 * 7.5) / 1e6, abs=1e-5)
    method, url, body, headers = s.calls[-1]
    assert url.endswith(f"/models/{GEMINI}:generateContent") and headers == {"x-goog-api-key": KEY}
    parts = body["contents"][0]["parts"]
    assert "1. Ficus hirta 粗叶榕" in parts[0]["text"] and "不要搜索网络" not in parts[0]["text"]
    assert [p["inline_data"]["mime_type"] for p in parts[1:]] == ["image/jpeg"] * 3
    img = Image.open(io.BytesIO(__import__("base64").b64decode(parts[1]["inline_data"]["data"])))
    assert not img.getexif() and max(img.size) <= llm_mod.MAX_SIDE
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert client.review(photos, fps, CANDS)["cached"] is True and len(s.calls) == 4


def test_gemini_errors_never_show_the_key(env):
    kv, cfg, photos, fps = env
    cfg.update({"llm": {"provider": "gemini"}})
    cases = [(Resp(429, {"error": {"code": 429, "message": "Your project is temporarily rate-limited to prevent "
                                   "exceeding its monthly spending cap."}}), "LLM_QUOTA"),
             (Resp(400, {"error": {"message": f"API key not valid: {KEY}"}}), "LLM_AUTH"),
             (Resp(404, {"error": {"message": "model not found"}}), "LLM_MODEL"),
             (Resp(400, {"error": {"message": "User location is not supported for the API use."}}), "LLM_REGION"),
             (Resp(200, {"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}), "UPSTREAM")]
    for i, (resp, code) in enumerate(cases):
        client = LlmClient(Secrets(gemini_api_key=KEY), kv, cfg, lambda r=resp: Session(r), sleep=lambda x: None)
        with pytest.raises(PbiError) as ei:
            client.review(photos[:1], [f"case-{i}"], CANDS)
        assert ei.value.code == code and KEY not in (ei.value.detail or "") and KEY not in ei.value.message
    flaky = Session(*[requests.ConnectionError("reset")] * 5)
    client = LlmClient(Secrets(gemini_api_key=KEY), kv, cfg, lambda: flaky, sleep=lambda x: None)
    with pytest.raises(PbiError) as ei:
        client.review(photos[4:], fps[4:], CANDS)
    assert ei.value.code == "NETWORK" and len(flaky.calls) == 5
    nokey = LlmClient(Secrets(), kv, cfg, lambda: flaky)
    assert nokey.state() == (False, "还没有设置 Gemini API key")
    with pytest.raises(NoKey):
        nokey.review(photos[4:], fps[4:], CANDS)


def test_gemini_key_check(env):
    kv, cfg, _photos, _fps = env
    s = Session(Resp(200, {"models": [{"name": f"models/{GEMINI}", "supportedGenerationMethods": ["generateContent"]},
                                      {"name": "models/embedding-1", "supportedGenerationMethods": ["embedContent"]}]}),
                Resp(403, {"error": {"message": "denied"}}))
    client = LlmClient(Secrets(), kv, cfg, lambda: s)
    out = client.test_key(KEY)
    assert out["ok"] is True and out["models"] == [GEMINI] and s.calls[0][3] == {"x-goog-api-key": KEY}
    with pytest.raises(PbiError) as ei:
        client.test_key(KEY)
    assert ei.value.code == "LLM_AUTH"
    with pytest.raises(NoKey):
        client.test_key("")


# -- HTTP endpoints -------------------------------------------------------------------------------------
def test_status_and_test_endpoint(live_server, monkeypatch):
    ctx = live_server.ctx
    if not ctx.llm:
        pytest.skip(f"llm unavailable: {ctx.unavailable}")
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: None)
    status, st = live_server.json("GET", "/api/status")
    assert status == 200 and st["llm"]["provider"] == "agy" and st["llm"]["available"] is False
    assert st["llm"]["mode"] == "off" and "agy" in st["llm"]["reason"]
    status, out = live_server.json("POST", "/api/llm/test", {}, {"X-PBI": "1"})
    assert status == 200 and out["ok"] is False and out["code"] == "NO_KEY"
    status, _ = live_server.json("PATCH", "/api/settings", {"llm": {"provider": "gemini"}}, {"X-PBI": "1"})
    assert status == 200
    status, out = live_server.json("POST", "/api/llm/test", {}, {"X-PBI": "1"})
    assert status == 200 and out["ok"] is False and out["code"] == "NO_KEY"
    status, err = live_server.json("PATCH", "/api/settings", {"llm": {"provider": "nope"}}, {"X-PBI": "1"})
    assert status == 400
    status, sec = live_server.json("GET", "/api/secrets")
    assert status == 200 and sec["gemini_api_key"]["set"] is False


def test_gemini_per_minute_limit_is_waited_out(env):
    """A free / low-tier key: 429 "retry in 21.5s" is not "quota used up"; a daily limit is."""
    kv, cfg, photos, fps = env
    cfg.update({"llm": {"provider": "gemini"}})
    minute = {"error": {"code": 429, "message": "You exceeded your current quota, please check your plan and billing "
              "details. Quota exceeded for metric: generate_content_requests, limit: 10. Please retry in 21.5s."}}
    waits = []
    s = Session(Resp(429, minute), Resp(429, minute), gemini_ok())
    client = LlmClient(Secrets(gemini_api_key=KEY), kv, cfg, lambda: s, sleep=waits.append)
    assert client.review(photos, fps, CANDS)["species"] == "Ficus variegata" and waits == [22.5, 22.5]
    day = {"error": {"code": 429, "message": minute["error"]["message"],
                     "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}
    client = LlmClient(Secrets(gemini_api_key=KEY), kv, cfg, lambda: Session(Resp(429, day)), sleep=waits.append)
    with pytest.raises(PbiError) as ei:
        client.review(photos[:1], ["other"], CANDS)
    assert ei.value.code == "LLM_QUOTA" and len(waits) == 2


def test_cancel_kills_a_running_cli_call(env, monkeypatch):
    """A real child process: cancelling must not leave it running for minutes."""
    kv, cfg, photos, fps = env
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: sys.executable)
    client = LlmClient(Secrets(), kv, cfg, lambda: None)
    real = client._run_process
    client._run = lambda cmd, **kw: real([sys.executable, "-c", "import time; time.sleep(60)"], **kw)
    got = []

    def call():
        try:
            client.review(photos, fps, CANDS)
        except PbiError as exc:
            got.append(exc)
    t = threading.Thread(target=call)
    t.start()
    deadline = time.monotonic() + 15
    while not client._procs and time.monotonic() < deadline:
        time.sleep(0.05)
    proc = next(iter(client._procs))
    client.cancel()
    t.join(10)
    assert not t.is_alive() and proc.poll() is not None and got[0].code == "CANCELLED"
    assert not client._stop.is_set()                                     # the next review works again
    # cancelled while the photos were still being prepared: no process is started any more
    real_jpeg, started = llm_mod.jpeg_bytes, []

    def jpeg(*a):
        client.cancel()
        return real_jpeg(*a)
    monkeypatch.setattr(llm_mod, "jpeg_bytes", jpeg)
    monkeypatch.setattr(llm_mod.subprocess, "Popen", lambda *a, **k: started.append(a))
    with pytest.raises(PbiError) as ei:
        client.review(photos[:1], ["late"], CANDS)
    assert ei.value.code == "CANCELLED" and started == []


def test_leftover_photos_are_removed_at_startup(env, tmp_path):
    kv, cfg, _photos, _fps = env
    left = tmp_path / "t" / "pbi-llm-abc"
    left.mkdir(parents=True)
    (left / "photo_1.jpg").write_bytes(b"x")
    LlmClient(Secrets(), kv, cfg, lambda: None, tmp_root=tmp_path / "t")
    assert not left.exists() and (tmp_path / "t").is_dir()


# -- other vendors --------------------------------------------------------------------------------------
def chat_ok(text='{"species": "Ficus pumila", "cn": "薜荔", "confidence": 0.7, "reason": "隐头果"}', **msg):
    return Resp(200, {"choices": [{"message": {"role": "assistant", "content": text, **msg}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 3000, "completion_tokens": 900, "total_tokens": 3900,
                                "completion_tokens_details": {"reasoning_tokens": 800}}})


def make(env, session, *, secrets=None, waits=None, **llm):
    kv, cfg, photos, fps = env
    cfg.update({"llm": llm})
    client = LlmClient(Secrets(**(secrets if secrets is not None else {"openai_api_key": KEY})), kv, cfg, lambda: session,
                       sleep=(waits.append if waits is not None else lambda s: None))
    return client, photos, fps


def test_registry_is_consistent(env):
    assert len(set(KEY_NAMES)) == len(KEY_NAMES) and all(k.endswith("_api_key") for k in KEY_NAMES)
    for v in VENDORS.values():
        assert v.kind in ("cli", "gemini", "openai") and bool(v.key_name) == (v.kind != "cli"), v.id
        assert v.kind != "openai" or v.id == "custom" or clean_base_url(v.base_url) == v.base_url, v.id
        assert all(m == "" or llm_mod._MODEL_RE.match(m) for m in v.models), v.id
    kv, cfg, *_ = env
    for vid in VENDORS:
        cfg.update({"llm": {"provider": vid, "model": "", "base_url": ""}})
        client = LlmClient(Secrets(), kv, cfg, lambda: None)
        assert client.provider == vid and client.describe() and isinstance(client.state()[0], bool)
    listed = client.providers()
    assert [p["id"] for p in listed] == list(VENDORS) and "" not in listed[1]["models"]


def test_openai_compatible_review(env):
    s = Session(chat_ok())
    client, photos, fps = make(env, s, provider="openai", effort="low", region="中国广东")
    assert client.state() == (True, "") and client.describe() == f"OpenAI API · {VENDORS['openai'].default_model}"
    ans = client.review(photos, fps, CANDS)
    assert ans["species"] == "Ficus pumila" and ans["provider"] == "openai"
    assert ans["usage"] == {"input_tokens": 3000, "output_tokens": 100, "thinking_tokens": 800, "total_tokens": 3900}
    assert ans["usd"] == pytest.approx((3000 * 2 + 900 * 10) / 1e6, abs=1e-5)
    _m, url, body, headers = s.calls[0]
    assert url == "https://api.openai.com/v1/chat/completions" and headers == {"Authorization": f"Bearer {KEY}"}
    assert body["model"] == client.model and body["reasoning_effort"] == "low" and s.proxies is None
    assert not {"temperature", "max_tokens", "response_format"} & set(body)
    text, *images = body["messages"][0]["content"]
    assert "1. Ficus hirta 粗叶榕" in text["text"] and "不要搜索网络" not in text["text"] and len(images) == 3
    head, data = images[0]["image_url"]["url"].split(",", 1)
    img = Image.open(io.BytesIO(__import__("base64").b64decode(data)))
    assert head == "data:image/jpeg;base64" and not img.getexif() and max(img.size) <= llm_mod.MAX_SIDE
    assert client.review(photos, fps, CANDS)["cached"] is True and len(s.calls) == 1
    env[1].update({"llm": {"effort": "high"}})                     # another effort: a different question
    s.responses.append(chat_ok('{"species": "Ficus hirta"}'))
    assert client.review(photos, fps, CANDS)["species"] == "Ficus hirta"


def test_reply_wrapped_in_reasoning_or_parts(env):
    thinking = '<think>候选 {1} 不像，{"species": "Ficus hirta"} 也不对</think>\n```json\n{"species": "Ficus pumila"}\n```'
    assert parse_answer(thinking)["species"] == "Ficus pumila"
    assert parse_answer('看 {叶} 缘：{"species": "Ficus pumila", "reason": "r"}')["species"] == "Ficus pumila"
    s = Session(chat_ok([{"type": "text", "text": '{"species": "Ficus '}, {"type": "text", "text": 'pumila"}'}]))
    client, photos, fps = make(env, s, provider="deepseek", secrets={"deepseek_api_key": KEY})
    assert client.review(photos, fps, CANDS)["species"] == "Ficus pumila"


def test_deepseek_is_told_to_think(env):
    """A relay had DeepSeek's thinking off: 0 thinking tokens at any effort until `thinking` was sent."""
    no = Resp(400, {"error": {"message": "Unknown parameter: thinking"}})
    s = Session(chat_ok(), no, chat_ok('{"species": "Ficus hirta"}'))
    client, photos, fps = make(env, s, provider="custom", model="deepseek-v4.1-flash-1214", effort="high",
                               base_url="https://relay.example.com", secrets={"llm_custom_api_key": KEY})
    client.review(photos, fps, CANDS)
    assert s.calls[0][2]["thinking"] == {"type": "enabled"} and s.calls[0][2]["reasoning_effort"] == "high"
    client.review(photos[:1], ["b"], CANDS)                         # a service that does not know it is asked again without
    assert "thinking" in s.calls[1][2] and not {"thinking", "reasoning_effort"} & set(s.calls[2][2])
    o = Session(chat_ok())
    client, photos, fps = make(env, o, provider="openai", model="", base_url="")
    client.review(photos, fps, CANDS)
    assert "thinking" not in o.calls[0][2]                          # OpenAI rejects parameters it does not know


def test_effort_setting_is_dropped_when_the_model_rejects_it(env):
    no = Resp(400, {"error": {"message": "Unrecognized request argument supplied: reasoning_effort"}})
    s = Session(no, chat_ok(), chat_ok('{"species": "Ficus hirta"}'))
    client, photos, fps = make(env, s, provider="openai", model="gpt-x")
    assert client.review(photos, fps, CANDS)["species"] == "Ficus pumila"
    assert ["reasoning_effort" in c[2] for c in s.calls] == [True, False]
    client.review(photos[:1], ["b"], CANDS)                         # remembered
    assert "reasoning_effort" not in s.calls[2][2] and len(s.calls) == 3
    old = Resp(400, {"error": {"message": "Thinking level is not supported for this model."}})
    g = Session(old, gemini_ok())
    client, photos, fps = make(env, g, provider="gemini", model="gemini-2.5-pro", secrets={"gemini_api_key": KEY})
    client.review(photos, fps, CANDS)
    assert ["thinkingConfig" in c[2]["generationConfig"] for c in g.calls] == [True, False]


@pytest.mark.parametrize("resp, code, says", [
    (Resp(401, {"error": {"message": f"Incorrect API key provided: {KEY}"}}), "LLM_AUTH", "key 无效"),
    (Resp(402, {"error": {"message": "Insufficient Balance"}}), "LLM_QUOTA", "额度"),
    (Resp(403, {"error": {"message": "当前24小时窗口的免费请求额度已用完；所有免费模型共享100次请求"}}), "LLM_QUOTA", "额度"),
    (Resp(403, {"error": {"message": "The shared limit of 100 free requests across all models has been reached"}}), "LLM_QUOTA", "额度"),
    (Resp(403, {"error": {"code": "unsupported_country_region_territory", "message": "Country, region, or territory not supported"}}),
     "LLM_REGION", "地区"),
    (Resp(404, {"error": {"message": "The model `gpt-x` does not exist"}}), "LLM_MODEL", "gpt-x"),
    (Resp(400, {"error": {"message": "Model Not Exist"}}), "LLM_MODEL", "gpt-x"),
    (Resp(400, {"error": {"message": "messages[0]: unknown variant `image_url`, expected `text`"}}), "LLM_MODEL", "看图"),
    (Resp(429, {"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}}), "LLM_QUOTA", "额度"),
    (Resp(200, {"error": {"message": "invalid model"}}), "LLM_MODEL", "gpt-x"),
    (Resp(200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}), "UPSTREAM", "没有给出"),
    (Resp(200, html=True), "UPSTREAM", "没有给出")])
def test_openai_compatible_errors(env, resp, code, says):
    s = Session(resp)
    client, photos, fps = make(env, s, provider="openai", model="gpt-x")
    with pytest.raises(PbiError) as ei:
        client.review(photos[:1], fps[:1], CANDS)
    assert ei.value.code == code and says in ei.value.message and len(s.calls) == 1
    assert KEY not in ei.value.message + (ei.value.detail or "")


def test_rate_limits_of_openai_compatible_services(env):
    """Many services answer 429 without saying how long: that is a reason to wait, not "used up"."""
    waits = []
    timed = Resp(429, {"error": {"message": "Rate limit reached for requests. Please try again in 850ms."}})
    header = Resp(429, {"error": {"message": "Too many requests"}})
    header.headers["retry-after"] = "7"
    s = Session(timed, header, Resp(429, {"error": {"message": "overloaded"}}), Resp(529, {"error": {}}), chat_ok())
    client, photos, fps = make(env, s, provider="openai", waits=waits)
    assert client.review(photos, fps, CANDS)["species"] == "Ficus pumila"
    assert waits == [pytest.approx(1.85), 8.0, 30, 20]


def test_a_key_only_goes_to_its_own_vendor(env):
    """The address in the settings belongs to the selected service: testing another service's key must
    not send it there."""
    s = Session(*[Resp(200, {"data": [{"id": "m1"}]}) for _ in range(3)])
    client, *_ = make(env, s, provider="openai", base_url="https://relay.example.com/v1/chat/completions/", model="m1",
                      secrets={"openai_api_key": KEY, "deepseek_api_key": "sk-deepseek-000000"})
    assert client.base_url == "https://relay.example.com/v1"
    assert client.test()["ok"] and s.calls[0][1] == "https://relay.example.com/v1/models"
    assert client.test_key(None, "deepseek_api_key")["ok"] and s.calls[1][1] == "https://api.deepseek.com/models"
    assert s.calls[1][3] == {"Authorization": "Bearer sk-deepseek-000000"}
    env[1].update({"llm": {"provider": "deepseek", "base_url": "", "model": ""}})
    out = client.test()                                              # signed in, but the model is not there
    assert not out["ok"] and out["code"] == "LLM_MODEL" and out["models"] == ["m1"] and "deepseek-flash" in out["message"]
    assert client.estimate_usd({"input_tokens": 1000, "output_tokens": 0}) == pytest.approx(0.0003)
    env[1].update({"llm": {"base_url": "https://relay.example.com/v1"}})
    assert client.estimate_usd({"input_tokens": 1000, "output_tokens": 0}) is None      # a relay has its own prices


def test_claude_model_list_uses_its_own_headers(env):
    s = Session(Resp(200, {"data": [{"id": "claude-sonnet-5-6", "type": "model"}]}), chat_ok())
    client, photos, fps = make(env, s, provider="anthropic", secrets={"anthropic_api_key": KEY})
    assert client.test()["ok"] and s.calls[0][3] == {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
    client.review(photos, fps, CANDS)
    assert s.calls[1][3] == {"Authorization": f"Bearer {KEY}"} and "reasoning_effort" not in s.calls[1][2]


def test_openrouter_key_is_checked_not_only_its_public_model_list(env):
    s = Session(Resp(401, {"error": {"message": "User not found"}}))
    client, *_ = make(env, s, provider="openrouter", secrets={"openrouter_api_key": KEY})
    with pytest.raises(PbiError) as ei:
        client.test()
    assert ei.value.code == "LLM_AUTH" and s.calls[0][1] == "https://openrouter.ai/api/v1/key"


def test_custom_local_service(env):
    s = Session(chat_ok(), Resp(404, html=True), requests.ConnectionError("refused"))
    client, photos, fps = make(env, s, provider="custom", secrets={})
    assert client.state() == (False, "自定义接口还没有填接口地址")
    env[1].update({"llm": {"base_url": "http://127.0.0.1:11434/v1"}})
    assert client.state() == (False, "自定义接口还没有填模型名")
    env[1].update({"llm": {"model": "qwen3-vl:8b"}})
    assert client.state() == (True, "")                              # no key needed
    ans = client.review(photos, fps, CANDS)
    assert ans["species"] == "Ficus pumila" and ans["usd"] is None and s.calls[0][3] == {}
    assert s.proxies == {"http": None, "https": None, "no_proxy": "127.0.0.1"}          # never through the proxy
    assert client.test()["ok"] is True                               # no model list: says so
    with pytest.raises(PbiError) as ei:
        client.test()
    assert ei.value.code == "NETWORK" and "127.0.0.1:11434" in ei.value.message


def test_no_proxy_for_local_services_really_bypasses_it(monkeypatch):
    """requests merges environment proxies and the session's own ones: the per-call setting must win."""
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    s = requests.Session()
    s.proxies = {"http": "http://127.0.0.1:9"}
    own = {"http": None, "https": None, "no_proxy": "192.168.1.5"}
    got = s.merge_environment_settings("http://192.168.1.5:1234/v1", own, None, None, None)["proxies"]
    assert not got.get("http") and not got.get("https") and not got.get("all")


def test_base_url_and_model_rules(env):
    for good, want in [("https://api.example.com/v1/", "https://api.example.com/v1"), ("", ""), (" https://a.b/v1/models ", "https://a.b/v1"),
                       ("http://localhost:1234/v1", "http://localhost:1234/v1"), ("http://192.168.1.5:80", "http://192.168.1.5:80"),
                       ("http://[::1]:1234/v1", "http://[::1]:1234/v1")]:
        assert clean_base_url(good) == want
    cfg = env[1]
    for bad in ("api.example.com/v1", "http://api.example.com/v1", "ftp://a/b", "https://user:pw@a.b/v1", "https://a.b/v1?key=1",
                "http://8.8.8.8/v1", "https://a.b:x/v1", "https:///v1", "http://localhost.evil.com/v1"):
        with pytest.raises(BadInput):
            cfg.update({"llm": {"base_url": bad}})
    # Google's name for Helium has no "4": the obvious guess is corrected, also in a config saved earlier
    assert cfg.update({"llm": {"model": "gemini-4-helium-medium"}})["llm"]["model"] == "gemini-helium-medium"
    assert clean_model("gemini-4-hydrogen") == "gemini-4-hydrogen"
    raw = json.loads(cfg.path.read_text(encoding="utf-8"))
    raw["llm"]["model"] = "gemini-4-helium-low"
    cfg.path.write_text(json.dumps(raw), encoding="utf-8")
    assert Config(cfg.path).get("llm.model") == "gemini-helium-low"


def test_agy_model_name_error_is_explained(env, monkeypatch):
    """What agy 1.6 really prints for a wrong name; it used to be reported as "no usable answer"."""
    kv, cfg, photos, fps = env
    cfg.update({"llm": {"provider": "agy", "model": "gemini-9-medium"}})
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: r"C:\fake\agy.exe")
    err = ('invalid model selection (--model "gemini-9-medium" --effort ""): model gemini-9-medium is not recognized as a known '
           "model or custom model in settings\nAvailable models:\n  Gemini Helium (Medium)")
    client = LlmClient(Secrets(), kv, cfg, lambda: None, run=FakeAgy(agy_json("ERROR", error=err)), sleep=lambda s: None)
    with pytest.raises(PbiError) as ei:
        client.review(photos, fps, CANDS)
    assert ei.value.code == "LLM_MODEL" and "gemini-9-medium" in ei.value.message


# -- Codex / Claude Code: a real child process behind an npm style .cmd file -------------------------------
FAKE_CLI = r'''
import json, os, sys
sys.stdin.reconfigure(encoding="utf-8"); sys.stdout.reconfigure(encoding="utf-8")
here, args = os.path.dirname(os.path.abspath(__file__)), sys.argv[1:]
prompt = "" if args[:2] in (["login", "status"], ["auth", "status"]) else sys.stdin.read()
with open(os.path.join(here, "calls.jsonl"), "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"args": args, "prompt": prompt, "files": sorted(os.listdir("."))}) + "\n")
mode = open(os.path.join(here, "mode.txt")).read()
if mode == "logged_out":
    print("Not logged in", file=sys.stderr); sys.exit(1)
answer = '{"species": "Ficus pumila", "cn": "薜荔", "reason": "50% & <隐头果>"}'
if args[0] == "exec":
    if mode == "limit":
        print("ERROR: You've hit your usage limit. Try again later.", file=sys.stderr); sys.exit(1)
    open(args[args.index("--output-last-message") + 1], "w", encoding="utf-8").write(answer)
    print("tokens used: 1234", file=sys.stderr); print(answer)
elif args[0] == "-p":
    bad = mode == "limit"
    print(json.dumps({"type": "result", "is_error": bad, "result": "You've hit your limit" if bad else answer,
                      "usage": {"input_tokens": 10, "cache_read_input_tokens": 5000, "output_tokens": 90}}))
'''


@pytest.fixture
def npm_cli(tmp_path, monkeypatch):
    """codex.cmd / claude.cmd in a folder with a blank in its name, as npm makes them."""
    d = tmp_path / "npm dir"
    d.mkdir()
    (d / "fake.py").write_text(FAKE_CLI, encoding="utf-8")
    (d / "mode.txt").write_text("ok")
    for name in ("codex", "claude"):
        (d / f"{name}.cmd").write_text(f'@echo off\r\n"{sys.executable}" "%~dp0fake.py" %*\r\n', encoding="ascii")
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: str(d / f"{v}.cmd"))
    return d


def cli_calls(d):
    return [json.loads(x) for x in (d / "calls.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("vid", ["codex", "claude"])
def test_codex_and_claude_code(env, npm_cli, tmp_path, vid):
    kv, cfg, photos, fps = env
    cfg.update({"llm": {"provider": vid, "effort": "low", "region": "广东 & 100% \"野外\""}})
    client = LlmClient(Secrets(), kv, cfg, lambda: None, sleep=lambda s: None, tmp_root=tmp_path / "t")
    ans = client.review(photos, fps, CANDS)
    assert ans["species"] == "Ficus pumila" and ans["reason"] == "50% & <隐头果>" and ans["usd"] is None
    call = cli_calls(npm_cli)[0]
    args = call["args"]
    assert call["files"] == ["photo_1.jpg", "photo_2.jpg", "photo_3.jpg"]
    assert '广东 & 100% "野外"' in call["prompt"] and "不要搜索网络" in call["prompt"] and "1. Ficus hirta 粗叶榕" in call["prompt"]
    if vid == "codex":
        assert args[args.index("--image") + 1] == "photo_1.jpg,photo_2.jpg,photo_3.jpg"
        assert args[-1] == "-" and args[-3] == "--output-last-message"      # --image must not swallow the "-"
        assert "model_reasoning_effort=low" in args and args[args.index("--sandbox") + 1] == "read-only"
        assert "--model" not in args                                       # empty = the CLI's own default
    else:
        assert args[args.index("--tools") + 1] == "Read" and args[args.index("--effort") + 1] == "low"
        assert args[args.index("--model") + 1] == "sonnet" and ans["usage"]["input_tokens"] == 5010
    assert not list((tmp_path / "t").iterdir())
    assert client.test()["ok"] is True
    (npm_cli / "mode.txt").write_text("limit")
    with pytest.raises(PbiError) as ei:
        client.review(photos[:1], ["other"], CANDS)
    assert ei.value.code == "LLM_QUOTA"
    (npm_cli / "mode.txt").write_text("logged_out")
    out = client.test()
    assert out["ok"] is False and out["code"] == "LLM_AUTH"
    with pytest.raises(PbiError) as ei:
        client.review(photos[:1], ["third"], CANDS)
    assert ei.value.code == "LLM_AUTH"


# -- one real picture -------------------------------------------------------------------------------------
def test_trial_tells_whether_the_model_sees(env):
    s = Session(chat_ok('{"object": "一片深绿色的叶子", "color": "绿色"}'), chat_ok('{"object": "一只猫", "color": "白色"}'),
                chat_ok("我看不到图片"))
    client, *_ = make(env, s, provider="openai")
    out = client.trial()
    assert out["ok"] and "能看图" in out["message"] and "3900 tokens" in out["message"]
    assert len(s.calls[0][2]["messages"][0]["content"]) == 2 and "这张图" in s.calls[0][2]["messages"][0]["content"][0]["text"]
    blind = client.trial()
    assert not blind["ok"] and "一只猫" in blind["message"]
    assert not client.trial()["ok"]
    nokey, *_ = make(env, s, provider="openai", secrets={})
    assert nokey.trial() == {"ok": False, "code": "NO_KEY", "message": "还没有设置 OpenAI API key"}


def test_providers_and_trial_over_http(live_server, monkeypatch):
    ctx = live_server.ctx
    if not ctx.llm:
        pytest.skip(f"llm unavailable: {ctx.unavailable}")
    monkeypatch.setattr(llm_mod, "find_cli", lambda v: None)
    status, out = live_server.json("GET", "/api/llm/providers")
    assert status == 200 and [p["id"] for p in out["providers"]] == list(VENDORS) and out["providers"][0]["installed"] is False
    status, sec = live_server.json("GET", "/api/secrets")
    assert set(KEY_NAMES) <= set(sec)
    status, cfg = live_server.json("PATCH", "/api/settings", {"llm": {"provider": "deepseek", "effort": "low"}}, {"X-PBI": "1"})
    assert status == 200 and cfg["llm"]["effort"] == "low"
    status, out = live_server.json("POST", "/api/llm/test", {"trial": True}, {"X-PBI": "1"})
    assert status == 200 and out == {"ok": False, "code": "NO_KEY", "message": "还没有设置 DeepSeek API key"}
    status, st = live_server.json("GET", "/api/status")
    assert st["llm"]["kind"] == "openai" and st["llm"]["label"] == "DeepSeek API" and st["llm"]["model"] == "deepseek-flash"
    status, err = live_server.json("PATCH", "/api/settings", {"llm": {"base_url": "http://example.com/v1"}}, {"X-PBI": "1"})
    assert status == 400 and "https" in err["error"]["message"]
    seen = {}
    monkeypatch.setattr(ctx.llm, "test_key", lambda key, name=None: seen.update(key=key, name=name) or {"ok": True})
    status, out = live_server.json("POST", "/api/secrets/moonshot_api_key/test", {"value": "sk-x"}, {"X-PBI": "1"})
    assert out["ok"] and seen == {"key": "sk-x", "name": "moonshot_api_key"}
