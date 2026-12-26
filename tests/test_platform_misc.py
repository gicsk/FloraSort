"""fsutil, net, errors and the AppContext builder."""
import json
import re
import threading
from pathlib import Path

import pytest
import requests

from florasort import fsutil, net
from florasort.config import Config
from florasort.errors import BadInput, Cancelled, Conflict, PbiError, QuotaExhausted, Upstream


# -- errors -------------------------------------------------------------------------------------------
def test_error_codes_and_status():
    e = BadInput("文件夹不存在", detail="x")
    assert (e.code, e.status) == ("BAD_INPUT", 400)
    assert e.to_dict() == {"code": "BAD_INPUT", "message": "文件夹不存在", "detail": "x"}
    assert Conflict("忙", code="BATCH_BUSY").to_dict()["code"] == "BATCH_BUSY"
    assert Conflict("忙", code="BATCH_BUSY").status == 409
    q = QuotaExhausted("额度用完", code="PLANTNET_QUOTA")
    assert (q.code, q.status) == ("PLANTNET_QUOTA", 429)
    assert Upstream("断网", code="NETWORK").status == 502
    assert PbiError("移动失败", code="MOVE_FAILED").status == 500
    assert PbiError("没有模型", code="MODEL_NOT_INSTALLED").status == 412
    assert PbiError("x", code="NOT_FOUND", status=410).status == 410
    assert (Cancelled().code, Cancelled().status, Cancelled().message) == ("CANCELLED", 499, "任务已取消")


# -- fsutil -------------------------------------------------------------------------------------------
def test_slug_and_short_id():
    assert fsutil.slug("2021-8-30") == "2021-8-30"
    assert fsutil.slug("云开山（徐） a/b?c:d") == "云开山_徐__a_b_c_d"
    assert fsutil.slug("Ficus hirta (var.)") == "Ficus_hirta_(var.)"
    assert fsutil.slug("..") == "_."
    assert fsutil.slug("") == "_"
    assert len(fsutil.slug("x" * 100)) == 40 and len(fsutil.slug("x" * 100, 10)) == 10
    sid = fsutil.short_id("云开山标本记录 2021")
    assert re.fullmatch(r"云开山标本记录_2021-[0-9a-f]{4}", sid)
    assert len(fsutil.short_id("y" * 80)) == 32 + 5


def test_now_iso_format():
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", fsutil.now_iso())


def test_write_and_read_json(tmp_path):
    path = tmp_path / "sub" / "x.json"
    fsutil.write_json(path, {"名": "粗叶榕", "n": [1, 2]})
    text = path.read_text(encoding="utf-8")
    assert "粗叶榕" in text   # ensure_ascii=False
    assert fsutil.read_json(path) == {"名": "粗叶榕", "n": [1, 2]}
    fsutil.write_json(path, [1])
    assert fsutil.read_json(path) == [1]
    assert list((tmp_path / "sub").iterdir()) == [path]   # no temp files left
    assert fsutil.read_json(tmp_path / "missing.json", {"d": 1}) == {"d": 1}
    (tmp_path / "bad.json").write_text("{oops", encoding="utf-8")
    assert fsutil.read_json(tmp_path / "bad.json", []) == []


# -- net ----------------------------------------------------------------------------------------------
def test_session_defaults(tmp_path, monkeypatch):
    cfg = Config(tmp_path / "config.json")
    s = net.session(cfg)
    assert s.headers["User-Agent"] == "FloraSort/1.0"
    assert s.trust_env is True
    retry = s.get_adapter("https://my-api.plantnet.org").max_retries
    assert retry.total == 3 and "GET" in retry.allowed_methods and "POST" not in retry.allowed_methods
    seen = {}

    def fake_request(self, method, url, **kw):
        seen.update(kw)
        r = requests.Response()
        r.status_code = 200
        return r

    monkeypatch.setattr(requests.Session, "request", fake_request)
    s.get("https://example.invalid/")
    assert seen["timeout"] == (15.0, 60.0)
    s.get("https://example.invalid/", timeout=5)
    assert seen["timeout"] == 5


class LosingServer:
    """Takes requests; loses the first answers (closes the connection). As an HTTP proxy it takes them for any host."""

    def __init__(self, lose):
        import socket
        self.lose, self.got = lose, []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            with c:
                data = b""
                while b"\r\n\r\n" not in data:
                    data += c.recv(65536)
                head, _, body = data.partition(b"\r\n\r\n")
                want = next((int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")), 0)
                while len(body) < want:
                    body += c.recv(65536)
                self.got.append((head.split()[0].decode(), body))
                if len(self.got) > self.lose:
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")


class NetConfig(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def test_a_post_somebody_waits_for_is_not_repeated_for_long(monkeypatch):
    import requests
    from florasort import net
    s, tried, clock = net.session(NetConfig({"network.proxy": "none"})), [], [0.0]
    adapter = s.get_adapter("https://x.invalid")

    def send(request, **_kw):
        tried.append(dict(request.headers))
        clock[0] += 2
        raise requests.ConnectTimeout("silent")
    monkeypatch.setattr(adapter._once, "send", send)
    monkeypatch.setattr(net.time, "sleep", lambda _s: None)
    monkeypatch.setattr(net.time, "monotonic", lambda: clock[0])
    for headers, times in (({}, 4), ({net.WITHIN: "3"}, 2)):
        tried.clear()
        with pytest.raises(requests.ConnectionError):
            s.post("https://x.invalid/q", data={"a": 1}, headers=headers)
        assert len(tried) == times and not any(net.WITHIN in h for h in tried)          # and it is not sent


@pytest.mark.parametrize("proxy", [False, True])
def test_a_post_that_was_sent_is_never_repeated(proxy):
    """urllib3 calls an answer that is lost behind a proxy a proxy error and would send the POST 3 more times."""
    import requests
    from florasort import net
    srv = LosingServer(lose=2)
    cfg = NetConfig({"network.proxy": "custom", "network.proxy_url": f"http://127.0.0.1:{srv.port}"} if proxy else {"network.proxy": "none"})
    s = net.session(cfg)
    url = "http://photo.invalid/x" if proxy else f"http://127.0.0.1:{srv.port}/x"
    with pytest.raises(requests.ConnectionError) as e:
        s.post(url, data={"image": "花" * 1000})
    assert e.value.pbi_sent is True and [m for m, _ in srv.got] == ["POST"]
    from urllib.parse import parse_qs
    assert parse_qs(srv.got[0][1].decode())["image"] == ["花" * 1000]
    assert s.get(url).text == "ok" and [m for m, _ in srv.got] == ["POST", "GET", "GET"]           # a GET is repeated
    assert s.post(url, files={"f": ("a.jpg", b"\xff\xd8" * 40000)}).text == "ok" and b"\xff\xd8" * 40000 in srv.got[-1][1]
    assert s.post(url, json={"a": 1}).request.body == b'{"a": 1}'                                  # callers see the body as it was
    srv.sock.close()


def test_a_post_is_repeated_while_there_is_no_connection(monkeypatch):
    import requests
    from florasort import net
    waits = []
    monkeypatch.setattr(net.time, "sleep", waits.append)
    srv = LosingServer(lose=0)
    srv.sock.close()
    s = net.session(NetConfig({"network.proxy": "none", "network.timeout_s": 0.3}))
    with pytest.raises(requests.ConnectionError) as e:
        s.post(f"http://127.0.0.1:{srv.port}/x", data={"a": 1})
    assert e.value.pbi_sent is False and waits == [0, 1, 2]
    s = net.session(NetConfig({"network.proxy": "custom", "network.proxy_url": "socks5://127.0.0.1:9"}))
    with pytest.raises(requests.RequestException) as e:
        s.post("http://photo.invalid/x", data={"a": 1})
    assert e.value.pbi_sent is False and len(waits) == 3                                           # not possible at all: no use trying again


def test_session_proxy_modes(tmp_path):
    cfg = Config(tmp_path / "config.json")
    cfg.update({"network": {"proxy": "none", "timeout_s": 10}})
    s = net.session(cfg)
    assert s.trust_env is False and s.proxies == {} and s.default_timeout == (10.0, 10.0)
    cfg.update({"network": {"proxy": "custom", "proxy_url": "http://127.0.0.1:7890"}})
    s = net.session(cfg)
    assert s.trust_env is False
    assert s.proxies == {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
    factory = net.session_factory(cfg)
    assert factory() is not factory()


def test_shared_sessions_reuse_per_thread_and_follow_settings(tmp_path):
    import threading
    cfg = Config(tmp_path / "config.json")
    shared = net.SharedSessions(cfg)
    a = shared()
    assert shared() is a and net.is_shared(a)
    other = []
    t = threading.Thread(target=lambda: other.append(shared()))
    t.start()
    t.join()
    assert other[0] is not a and net.is_shared(other[0])     # one per thread (Session is not thread-safe)
    closed = []
    a.close = lambda: closed.append("a")
    net.release(a)
    assert closed == []                                      # release() keeps a shared session open
    cfg.update({"network": {"proxy": "custom", "proxy_url": "http://127.0.0.1:7890"}})
    b = shared()                                             # new settings: new session, old one closed
    assert b is not a and closed == ["a"] and b.proxies["https"] == "http://127.0.0.1:7890"
    assert shared() is b
    cfg.update({"network": {"timeout_s": 10}})
    c = shared()
    assert c is not b and c.default_timeout == (10.0, 10.0)
    fresh = net.session(cfg)
    fresh.close = lambda: closed.append("fresh")
    net.release(fresh)                                       # a fresh session is closed as before
    assert closed[-1] == "fresh"
    c.close = lambda: closed.append("c")
    shared.close_all()
    assert "c" in closed


def test_api_clients_share_sessions_and_shutdown_closes_them(app_ctx):
    from florasort.app import shutdown
    shared = app_ctx.sessions
    assert isinstance(shared, net.SharedSessions)
    if app_ctx.plantnet:
        assert app_ctx.plantnet._session_factory is shared
    if app_ctx.botai:
        assert app_ctx.botai._session_factory is shared
    if app_ctx.names:
        assert app_ctx.names.gbif.session_factory is shared and app_ctx.names.inat.session_factory is shared
    if app_ctx.models:                                       # downloads keep a fresh session each
        assert not isinstance(app_ctx.models.session_factory, net.SharedSessions)
    s = shared()
    closed = []
    s.close = lambda: closed.append(1)
    shutdown(app_ctx)
    assert closed == [1]


# -- AppContext -----------------------------------------------------------------------------------------
def test_placeholder_behaviour():
    from florasort.app import Placeholder
    p = Placeholder("engine", "ModuleNotFoundError: x")
    assert not p
    assert p.available is False
    assert not hasattr(p, "status")
    with pytest.raises(PbiError) as ei:
        p.status()
    assert ei.value.status == 503 and "engine" in ei.value.message


def test_build_context_overrides_and_placeholders(tmp_path, monkeypatch):
    import importlib
    from florasort import app as app_mod

    real_import = importlib.import_module

    def fake_import(name, *a, **kw):
        if name == "florasort.layers":
            raise ImportError("simulated missing layers module")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(app_mod.importlib, "import_module", fake_import)

    class FakePlantNet:
        def configured(self):
            return True

    class FakeRunner:
        def __init__(self, ctx):
            self.ctx = ctx

    fake_pn = FakePlantNet()
    ctx = app_mod.build_context(home=str(tmp_path), mode="headless", plantnet=fake_pn, runner=FakeRunner,
                                debug=True)
    try:
        assert ctx.plantnet is fake_pn and "plantnet" not in ctx.unavailable
        assert isinstance(ctx.runner, FakeRunner) and ctx.runner.ctx is ctx
        assert not ctx.layers and "layers" in ctx.unavailable
        assert ctx.debug is True and ctx.mode == "headless"
        assert ctx.paths.root == tmp_path and (tmp_path / "logs").is_dir()
        assert isinstance(ctx.http(), requests.Session)
        with pytest.raises(ImportError):
            app_mod.build_context(home=str(tmp_path / "s"), mode="headless", strict=True)
        with pytest.raises(TypeError):
            app_mod.build_context(home=str(tmp_path), nonsense=1)
    finally:
        app_mod.shutdown(ctx)


def test_override_class_is_instantiated(tmp_path):
    from florasort.app import build_context, shutdown

    class FakeBotAI:
        def configured(self):
            return False

    ctx = build_context(home=str(tmp_path), mode="headless", botai=FakeBotAI)
    try:
        assert isinstance(ctx.botai, FakeBotAI)
    finally:
        shutdown(ctx)


def test_cli_parser_knows_every_command():
    from florasort import cli
    ap = cli.build_parser()
    for argv in (["serve", "--port", "0"], ["selftest"], ["identify", "D:\\x", "--botclip", "uncertain"],
                 ["apply", "b1", "--undo"], ["checklist", "import", "a.txt"], ["library", "scan"],
                 ["checklist", "inat", "--lat", "22.5", "--lng", "114.5", "--radius", "10"],
                 ["checklist", "inat", "--folder", "D:\\x", "--min-count", "2"],
                 ["layer", "export", "id", "D:\\out"], ["models", "activate", "bioclip-2"],
                 ["runtime", "use-python", "C:\\py.exe"], ["import-legacy", "D:\\old"]):
        assert ap.parse_args(argv).func
    assert set(cli.COMMANDS) == {"serve", "selftest", "identify", "apply", "checklist", "library", "layer",
                                 "models", "runtime", "import-legacy"}


def test_version_is_the_same_everywhere():
    """The exe's file properties once stayed behind the program's version."""
    root = Path(__file__).resolve().parents[1]
    v = __import__("florasort").__version__
    assert f'version = "{v}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f"FloraSort-{v}-win64.zip" in (root / "README.md").read_text(encoding="utf-8")
    info = (root / "build" / "version_info.txt").read_text(encoding="utf-8")
    quad = ", ".join((v.split(".") + ["0"] * 4)[:4])            # Windows wants four numbers there
    assert f"filevers=({quad})" in info and f"prodvers=({quad})" in info
    assert f"'FileVersion', '{v}'" in info and f"'ProductVersion', '{v}'" in info
