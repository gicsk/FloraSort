"""Integration: the real server in a thread (SPEC 7.1 / 12 test_server_security)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from florasort.app import build_context, shutdown, start_server


# -- authentication -------------------------------------------------------------------------------
def test_api_without_credentials_is_401_json(live_server):
    status, hdrs, body = live_server.request("GET", "/api/status", token=False)
    assert status == 401
    assert hdrs["content-type"].startswith("application/json")
    err = json.loads(body)["error"]
    assert err["code"] == "UNAUTHORIZED" and "FloraSort" in err["message"]


def test_page_without_credentials_is_401_chinese_html(live_server):
    status, hdrs, body = live_server.request("GET", "/", token=False)
    assert status == 401
    assert hdrs["content-type"].startswith("text/html")
    assert "请从 FloraSort 程序打开" in body.decode("utf-8")


def test_token_header_and_cookie_both_work(live_server):
    status, data = live_server.json("GET", "/api/status")
    assert status == 200 and data["app"] == "FloraSort" and data["version"] == __import__("florasort").__version__
    status, data = live_server.json("GET", "/api/status", token=False, cookie=True)
    assert status == 200 and data["mode"] == "headless"
    status, _ = live_server.json("GET", "/api/status", token=False, headers={"Cookie": "pbi_s=wrong"})
    assert status == 401
    status, _ = live_server.json("GET", "/api/status", token=False, headers={"X-PBI-Token": "wrong"})
    assert status == 401


def test_auth_sets_cookie_and_redirects(live_server):
    status, hdrs, _ = live_server.request("GET", f"/auth?t={live_server.token}", token=False)
    assert status == 303
    assert hdrs["location"] == "/"
    cookie = hdrs["set-cookie"]
    assert cookie.startswith(f"pbi_s={live_server.token}")
    for attr in ("HttpOnly", "SameSite=Strict", "Path=/"):
        assert attr in cookie
    status, hdrs, _ = live_server.request("GET", f"/auth?t={live_server.token}&next=/settings.html", token=False)
    assert status == 303 and hdrs["location"] == "/settings.html"


@pytest.mark.parametrize("nxt", ["//evil.example/x", "http://evil.example/", "/\\evil", "/../x"])
def test_auth_next_must_be_local(live_server, nxt):
    status, hdrs, _ = live_server.request("GET", f"/auth?t={live_server.token}&next={nxt}", token=False)
    assert status == 303 and hdrs["location"] == "/"


def test_auth_with_wrong_token(live_server):
    status, hdrs, body = live_server.request("GET", "/auth?t=nope", token=False)
    assert status == 401 and "set-cookie" not in hdrs
    status, hdrs, _ = live_server.request("GET", "/auth", token=False)
    assert status == 401


# -- Host / CSRF ---------------------------------------------------------------------------------
@pytest.mark.parametrize("host", ["evil.example", "localhost:{port}", "127.0.0.1", "127.0.0.1:1"])
def test_wrong_host_is_403(live_server, host):
    status, _, _ = live_server.request("GET", "/api/status", headers={"Host": host.format(port=live_server.port)})
    assert status == 403


def test_post_requires_x_pbi_header(live_server):
    status, _, body = live_server.request("POST", "/api/heartbeat", body={}, token=False, cookie=True)
    assert status == 403
    assert json.loads(body)["error"]["code"] == "FORBIDDEN"
    status, _ = live_server.json("POST", "/api/heartbeat", body={}, token=False, cookie=True,
                                 headers={"X-PBI": "1"})
    assert status == 200
    status, _ = live_server.json("POST", "/api/heartbeat", body={})   # token header also qualifies
    assert status == 200


def test_post_with_foreign_origin_is_403(live_server):
    h = {"X-PBI": "1", "Origin": "http://evil.example"}
    status, _, _ = live_server.request("POST", "/api/heartbeat", body={}, token=False, cookie=True, headers=h)
    assert status == 403
    h["Origin"] = f"http://127.0.0.1:{live_server.port}"
    status, _, _ = live_server.request("POST", "/api/heartbeat", body={}, token=False, cookie=True, headers=h)
    assert status == 200


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE"])
def test_other_unsafe_methods_need_header(live_server, method):
    status, _, _ = live_server.request(method, "/api/settings", body={}, token=False, cookie=True)
    assert status == 403


def test_options_is_rejected_without_cors(live_server):
    status, hdrs, _ = live_server.request("OPTIONS", "/api/status",
                                          headers={"Origin": "http://evil.example",
                                                   "Access-Control-Request-Method": "POST"})
    assert status in (403, 405)
    assert not any(k.startswith("access-control-") for k in hdrs)


# -- headers ------------------------------------------------------------------------------------
def test_security_headers(live_server):
    status, hdrs, _ = live_server.request("GET", "/api/status")
    assert hdrs["cache-control"] == "no-store"
    assert hdrs["x-content-type-options"] == "nosniff"
    assert not any(k.startswith("access-control-") for k in hdrs)
    status, hdrs, body = live_server.request("GET", "/")
    assert status == 200 and hdrs["content-type"].startswith("text/html")
    assert hdrs["content-security-policy"].startswith("default-src 'self'")
    assert "connect-src 'self'" in hdrs["content-security-policy"]
    assert hdrs["cache-control"] == "no-store"


# -- path traversal -----------------------------------------------------------------------------
@pytest.mark.parametrize("path", [
    "/b/../config.json", "/b/..%2fconfig.json", "/%2e%2e/config.json", "/static/../app.py",
    "/static/..%5c..%5cconfig.json", "/static/C:/Windows/win.ini", "/b/x/thumbs/../../config.json",
    "/b/no-such-batch/thumbs/NOT_A_THUMB.jpg", "/b/no-such-batch/photo?g=999&i=999",
    "/api/jobs/../settings", "/nope.html", "/static/does-not-exist.css",
])
def test_traversal_and_unknown_paths_are_404(live_server, path):
    status, _, body = live_server.request("GET", path)
    assert status == 404, (path, body[:200])
    assert b"secrets" not in body and b"schema" not in body


def test_unknown_api_path_is_json_404(live_server):
    status, hdrs, body = live_server.request("GET", "/api/nothing-here")
    assert status == 404 and hdrs["content-type"].startswith("application/json")
    assert json.loads(body)["error"]["code"] == "NOT_FOUND"


def test_static_serves_ui_files_only(live_server, tmp_path, monkeypatch):
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<!doctype html><title>t</title>首页", encoding="utf-8")
    (ui / "app.css").write_text("body{}", encoding="utf-8")
    (ui / "settings.html").write_text("设置", encoding="utf-8")
    monkeypatch.setattr("florasort.server.app.ui_dir", lambda: ui)
    status, hdrs, body = live_server.request("GET", "/")
    assert status == 200 and "首页" in body.decode("utf-8")
    status, hdrs, body = live_server.request("GET", "/static/app.css")
    assert status == 200 and hdrs["content-type"].startswith("text/css")
    status, _, body = live_server.request("GET", "/settings.html")
    assert status == 200 and body.decode("utf-8") == "设置"
    assert live_server.request("GET", "/Settings.html")[0] == 404


# -- system / settings / jobs endpoints ----------------------------------------------------------
def test_status_degrades_with_missing_components(live_server):
    status, data = live_server.json("GET", "/api/status")
    assert status == 200
    for key in ("plantnet", "botai", "bioclip", "library", "jobs", "wcvp", "data_dir", "wizard_done"):
        assert key in data
    assert data["botai"]["clip_limit"] == 100
    assert data["jobs"] == {"active": 0}


def test_settings_roundtrip(live_server):
    status, cfg = live_server.json("GET", "/api/settings")
    assert status == 200 and cfg["schema"] == 4
    status, cfg = live_server.json("PATCH", "/api/settings", body={"plantnet": {"project": "all"}, "bogus": 1})
    assert status == 200 and cfg["plantnet"]["project"] == "all" and "bogus" not in cfg
    status, err = live_server.json("PATCH", "/api/settings", body={"botai": {"clip_mode": "always"}})
    assert status == 400 and err["error"]["code"] == "BAD_INPUT"
    status, err = live_server.json("PATCH", "/api/settings", body=b"[1,2]")
    assert status == 400
    status, err = live_server.json("PATCH", "/api/settings", body=b"{not json")
    assert status == 400 and "JSON" in err["error"]["message"]


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI")
def test_secrets_endpoints(live_server):
    status, st = live_server.json("GET", "/api/secrets")
    assert status == 200 and st["plantnet_api_key"]["set"] is False
    status, item = live_server.json("PUT", "/api/secrets/plantnet_api_key", body={"value": "FAKEkey-abcdefgh1234"})
    assert status == 200 and item == {"set": True, "last4": "1234", "source": "dpapi"}
    status, st = live_server.json("GET", "/api/secrets")
    assert "FAKEkey" not in json.dumps(st)
    status, item = live_server.json("DELETE", "/api/secrets/plantnet_api_key")
    assert status == 200 and item["set"] is False
    status, err = live_server.json("PUT", "/api/secrets/aws_key", body={"value": "x"})
    assert status == 404
    status, res = live_server.json("POST", "/api/secrets/botai_api_key/test", body={"value": None})
    assert status == 200 and res["ok"] is False and res["code"] == "NO_KEY"


def test_jobs_endpoints(live_server):
    import threading
    gate = threading.Event()
    job = live_server.ctx.jobs.submit("batch", lambda j: gate.wait(5), title="t", meta={"batch_id": "b"})
    status, jobs = live_server.json("GET", "/api/jobs?active=1")
    assert status == 200 and [j["id"] for j in jobs] == [job.id]
    status, j = live_server.json("GET", f"/api/jobs/{job.id}")
    assert status == 200 and j["meta"] == {"batch_id": "b"}
    gate.set()
    job.wait(5)
    status, res = live_server.json("POST", f"/api/jobs/{job.id}/cancel")
    assert status == 200 and res == {"ok": True}
    assert live_server.json("GET", "/api/jobs/j999")[0] == 404
    status, jobs = live_server.json("GET", "/api/jobs?active=1")
    assert jobs == []


def test_open_path_restricted(live_server, tmp_path):
    status, err = live_server.json("POST", "/api/open", body={"path": "C:\\Windows"})
    assert status == 400 and err["error"]["code"] == "BAD_INPUT"
    status, err = live_server.json("POST", "/api/open", body={"path": "relative"})
    assert status == 400
    status, err = live_server.json("POST", "/api/open", body={"path": str(live_server.ctx.paths.root / "nope")})
    assert status == 404


def test_heartbeat_updates_timestamp(live_server):
    before = live_server.ctx.last_heartbeat
    time.sleep(0.02)
    assert live_server.json("POST", "/api/heartbeat", body={})[0] == 200
    assert live_server.ctx.last_heartbeat > before


def test_diagnostics_bundle(live_server):
    import zipfile
    status, res = live_server.json("POST", "/api/diagnostics", body={"anonymize_paths": True})
    assert status == 200
    path = Path(res["path"])
    assert path.parent == live_server.ctx.paths.diag and path.exists()
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        assert "config.json" in names and "version.json" in names
        cfg_text = zf.read("status.json").decode("utf-8")
    assert str(live_server.ctx.paths.root) not in cfg_text


def _anon(tmp_path, folders=(), roots=(r"E:\植物 归档",)):
    from types import SimpleNamespace as NS
    from florasort.batches import batch_id
    from florasort.server.api_system import _anonymizer
    rows = [{"folder": f, "batch_id": batch_id(f)} for f in folders]
    return _anonymizer(NS(batches=NS(list=lambda: rows), library=NS(config=lambda: {"roots": list(roots)}),
                          paths=NS(root=tmp_path / "home")), True), rows


def test_diagnostics_hide_batch_names(tmp_path):
    """The folder name (often with a person's name) is in batch ids and job titles too."""
    anon, rows = _anon(tmp_path, [r"D:\照片\2021.8 云开山（张三）"])
    bid = rows[0]["batch_id"]
    text = "\n".join([f"batch {bid} saved without starting", "job j1 queued: 识别 2021.8 云开山（张三） (batch, lane compute)",
                      f"GET /b/{bid}/results.json", "job j2 queued: 识别 罗浮山 张三 (batch, lane compute)",      # deleted since
                      "batch 罗浮山_张三-0a1b2c deleted", json.dumps({"title": "识别 罗浮山 张三", "batch_id": bid}, ensure_ascii=False)])
    out = anon(text)
    assert "张三" not in out and "云开山" not in out and "罗浮山" not in out
    assert out.count("<批次1>") == 3 and "job j1 queued" in out and "saved without starting" in out


def test_diagnostics_hide_whole_paths(tmp_path):
    """Up to the end of the name: with spaces, on a network share, escaped in JSON, below a known folder."""
    anon, _rows = _anon(tmp_path, [r"D:\照片\2021.8 云开山（张三）"])
    paths = [r"D:\工作 资料\张三 的照片\a b.jpg", r"\\nas\共享 盘\张三\c.jpg", r"D:\照片\2021.8 云开山（张三）\张三 2\d.jpg", r"E:\植物 归档\张三\e.jpg"]
    for p in paths:
        for text in (f"cannot read {p}: [Errno 2] No such file: {p!r}", json.dumps({"p": p}, ensure_ascii=False), p.replace("\\", "/")):
            assert "张三" not in anon(text), text
    long = "D:" + "\\" + "\\".join(["张三 的照片", "x" * 200, "a.jpg"])
    for p in ("\\\\?\\" + long, r"\\?\UNC\nas\共享 盘\张三\c.jpg"):                 # as paths.long_path makes them
        for text in (f"cannot read {p}: x", f"[WinError 3] 系统找不到指定的路径。: {p!r}"):
            assert "张三" not in anon(text) and "共享" not in anon(text), text
    kept = "GET http://127.0.0.1:8080/api/status -> 200; job j1 finished: done"
    assert anon(kept) == kept and "No such file" in anon(f"cannot read {paths[0]}: [Errno 2] No such file")


def test_diagnostics_hide_names_that_begin_like_a_known_one(tmp_path):
    """"2021-8-30" is a batch, "2021-8-30 张三" was one: nothing of the longer name may be left. Whole drives too."""
    for folders, roots, texts in (
            ([r"D:\照片\2021-8-30", r"D:\照片\云开山"], [r"E:\植物"],
             ["job j2 queued: 识别 2021-8-30 张三 (batch, lane compute)", r"cannot read D:\照片\2021-8-30 张三\a.jpg: x",
              r"cannot read D:\照片\云开山 张三\a.jpg: x", r"thumbnail failed for E:\植物（张三）\a.jpg: x",
              json.dumps({"title": "识别 2021-8-30（张三）", "f": r"E:\植物 张三\b"}, ensure_ascii=False)]),
            (["F:\\"], ["E:\\"], [r"无法读取照片：E:\兰科 Orchidaceae\张三 2021\a.jpg（拒绝访问）", r"cannot read F:\张三 2021\a.jpg: x",
                               "job j2 queued: 识别 罗浮山 张三 (batch, lane compute)"])):
        anon, _rows = _anon(tmp_path, folders, roots)
        for text in texts:
            out = anon(text)
            assert not any(w in out for w in ("张三", "罗浮山", "兰科")), (text, out)
    anon, rows = _anon(tmp_path, [r"D:\照片\2021-8-30"])
    assert anon(r"batch x: photo folder D:\照片\2021-8-30 -> D:\照片\2021-8-30\b") .startswith("batch x: photo folder <批次文件夹1> -> <批次文件夹1>")
    assert anon("job j1 queued: 识别 2021-8-30 (batch, lane compute)") == "job j1 queued: 识别 <批次文件夹1> (batch, lane compute)"
    assert anon("job j1 queued: 分组 2021-8-30 (batch, lane compute)") == "job j1 queued: 分组 <批次文件夹1> (batch, lane compute)"
    assert "Lab trip" not in anon('{"title": "分组 Lab trip"}') + anon("job j2 queued: 分组 Lab trip (batch, lane compute)")       # deleted since
    assert "张三" not in anon("library config saved: 1 root(s), exclude ['未鉴定', '张三的照片']")       # a log of an earlier version


def test_diagnostics_do_not_get_stuck_on_odd_texts(tmp_path):
    anon, _rows = _anon(tmp_path, [r"D:\\照片\\批次 1"])
    t0 = time.monotonic()
    for part in ("\\", "'", "a:", "识别 ", "-0a1b2c", "云", "//a"):
        anon(part * 20000)
    assert time.monotonic() - t0 < 20                       # took hours before the lengths were bounded


def test_quit_sets_stop_event(live_server):
    assert live_server.json("POST", "/api/quit", body={})[0] == 200
    assert live_server.ctx.stop_event.wait(3)


# -- server.json and florasort-cli serve ----------------------------------------------------------------------
def test_server_json_written_and_removed(tmp_path):
    ctx = build_context(home=str(tmp_path), mode="headless")
    start_server(ctx)
    info = json.loads((tmp_path / "run" / "server.json").read_text(encoding="utf-8"))
    assert info["port"] == ctx.port and info["token"] == ctx.token and info["pid"] == os.getpid()
    assert info["mode"] == "headless" and info["started"]
    shutdown(ctx)
    assert not (tmp_path / "run" / "server.json").exists()
    shutdown(ctx)   # idempotent


def test_two_servers_get_different_ports_and_tokens(tmp_path):
    a = start_server(build_context(home=str(tmp_path / "a"), mode="headless"))
    b = start_server(build_context(home=str(tmp_path / "b"), mode="headless"))
    try:
        assert a.port != b.port and a.token != b.token
    finally:
        shutdown(a)
        shutdown(b)


def test_pbi_serve_subprocess(tmp_path):
    """`florasort-cli serve` end to end: first stdout line is JSON, the API answers, closing stdin stops it."""
    import urllib.request
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "florasort", "serve", "--home", str(tmp_path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, cwd=str(root), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        line = proc.stdout.readline().decode("utf-8")
        info = json.loads(line)
        assert set(info) >= {"url", "port", "token"}
        assert info["url"] == f"http://127.0.0.1:{info['port']}/"
        assert (tmp_path / "run" / "server.json").exists()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(info["url"] + "api/status", headers={"X-PBI-Token": info["token"]})
        with opener.open(req, timeout=10) as r:
            assert r.status == 200 and json.loads(r.read())["mode"] == "headless"
        proc.stdin.close()
        assert proc.wait(20) == 0
        assert not (tmp_path / "run" / "server.json").exists()
        assert (tmp_path / "logs" / "app.log").exists()
        assert info["token"] not in (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)
        proc.stdout.close()
        proc.stderr.close()


def test_notify_existing_and_focus(live_server):
    from florasort.shell import instance
    calls = []

    class FakeShell:
        def pick_folder(self, title, initial):
            calls.append(("pick", title, initial))
            return "D:\照片\2021-8-30"

        def focus(self):
            calls.append(("focus",))

        def quit(self):
            calls.append(("quit",))

    live_server.ctx.shell = FakeShell()
    assert instance.notify_existing(live_server.ctx.paths) is True
    assert ("focus",) in calls
    status, res = live_server.json("POST", "/api/dialog/folder", body={"title": "选择照片文件夹", "initial": None})
    assert status == 200 and res == {"path": "D:\照片\2021-8-30"}
    assert ("pick", "选择照片文件夹", None) in calls


def test_notify_existing_without_server(tmp_path):
    from florasort.paths import Paths
    from florasort.shell import instance
    assert instance.notify_existing(Paths.from_root(tmp_path)) is False


@pytest.mark.parametrize("size", [10, 200_000, 2_000_000])
def test_unread_bodies_do_not_reset_the_connection(live_server, size):
    """Denied POSTs and handlers that ignore the body must still deliver their response."""
    body = b"x" * size
    for _ in range(5):
        status, _, _ = live_server.request("POST", "/api/heartbeat", body=body, token=False, cookie=True)
        assert status == 403
        status, _, _ = live_server.request("POST", "/api/heartbeat", body=body)
        assert status == 200


def test_open_never_runs_programs(live_server, monkeypatch):
    """Files of the allowed types open with their program; anything else is only shown in Explorer."""
    from florasort.shell import window
    root = live_server.ctx.paths.root
    (root / "evil.bat").write_text("@echo off", encoding="ascii")
    (root / "export.csv").write_text("a,b", encoding="utf-8")
    started, revealed = [], []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p), raising=False)
    monkeypatch.setattr(window, "reveal_in_explorer", lambda p: revealed.append(p) or True)
    status, res = live_server.json("POST", "/api/open", body={"path": str(root / "evil.bat")})
    assert status == 200 and res == {"revealed": True}
    assert started == [] and revealed == [str(root / "evil.bat")]
    assert live_server.json("POST", "/api/open", body={"path": str(root / "export.csv")})[0] == 200
    assert live_server.json("POST", "/api/open", body={"path": str(root)})[0] == 200
    assert started == [str(root / "export.csv"), str(root)]


def test_settings_cannot_switch_worker_python(live_server):
    status, err = live_server.json("PATCH", "/api/settings", body={"bioclip": {"python_exe": "C:\\x\\evil.exe"}})
    assert status == 400 and err["error"]["code"] == "BAD_INPUT"
    assert live_server.ctx.config.get("bioclip.python_exe") is None
    status, cfg = live_server.json("PATCH", "/api/settings", body={"bioclip": {"python_exe": None, "batch_size": 8}})
    assert status == 200 and cfg["bioclip"]["batch_size"] == 8


@pytest.mark.parametrize("info, focused, code, said", [
    ({"app": "FloraSort"}, True, 0, None), ({"port": 1}, True, 1, "测试版 PlantBatchID 还开着"), (None, False, 1, "已经在运行，请先关闭它")])
def test_second_start_beside_the_old_or_the_new_version(tmp_path, monkeypatch, info, focused, code, said):
    from florasort import app
    from florasort.paths import Paths
    from florasort.shell import instance
    boxes, paths = [], Paths.from_root(tmp_path)
    paths.run.mkdir(parents=True)
    if info:
        paths.server_json.write_text(json.dumps(info), encoding="utf-8")
    monkeypatch.setattr(instance, "acquire", lambda: False)
    monkeypatch.setattr(instance, "notify_existing", lambda _p: focused)
    monkeypatch.setattr(app, "_message_box", lambda text, *a: boxes.append(text))
    assert app.run_gui(["--home", str(tmp_path)]) == code
    assert boxes == [] if said is None else len(boxes) == 1 and said in boxes[0]
