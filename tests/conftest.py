"""Shared test setup (SPEC 12).

- Every test gets PBI_HOME = tmp_path, and the key env vars are cleared unless it is marked
  `network`.
- Markers: worker (needs PBI_WORKER_PYTHON + PBI_TEST_MODEL_DIR), network (needs PLANTNET_API_KEY /
  BOTAI_API_KEY or PBI_RUN_NETWORK=1), frozen (needs dist/FloraSort/florasort-cli.exe or PBI_DIST) — skipped
  automatically when their requirements are missing.
- Fixtures: `pbi_home`, `app_ctx` (headless AppContext on tmp_path, shut down afterwards) and
  `live_server` (that context served on 127.0.0.1 with a raw http.client helper).

Tests must copy any real photo into tmp_path before touching it; never move user files.
"""
from __future__ import annotations

import http.client
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

KEY_VARS = ("PLANTNET_API_KEY", "BOTAI_API_KEY")


def dist_dir() -> Path:
    return Path(os.environ.get("PBI_DIST") or ROOT / "dist" / "FloraSort")


def pytest_configure(config):
    config.addinivalue_line("markers", "worker: needs a real BioCLIP worker (PBI_WORKER_PYTHON and PBI_TEST_MODEL_DIR)")
    config.addinivalue_line("markers", "network: uses real web services; needs PLANTNET_API_KEY / BOTAI_API_KEY "
                                       "or PBI_RUN_NETWORK=1 (may spend a little quota)")
    config.addinivalue_line("markers", "frozen: needs the built dist (dist/FloraSort/florasort-cli.exe or PBI_DIST)")


def pytest_collection_modifyitems(config, items):
    worker_ok = bool(os.environ.get("PBI_WORKER_PYTHON") and os.environ.get("PBI_TEST_MODEL_DIR"))
    network_ok = any(os.environ.get(k) for k in KEY_VARS) or os.environ.get("PBI_RUN_NETWORK") == "1"
    frozen_ok = (dist_dir() / "florasort-cli.exe").is_file()
    skips = {
        "worker": (worker_ok, "needs PBI_WORKER_PYTHON and PBI_TEST_MODEL_DIR"),
        "network": (network_ok, "needs PLANTNET_API_KEY / BOTAI_API_KEY or PBI_RUN_NETWORK=1"),
        "frozen": (frozen_ok, f"needs {dist_dir() / 'florasort-cli.exe'}"),
    }
    for item in items:
        for marker, (ok, reason) in skips.items():
            if not ok and item.get_closest_marker(marker) is not None:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(autouse=True)
def pbi_home(tmp_path, monkeypatch, request) -> Path:
    """PBI_HOME points at this test's tmp_path; real keys only reach `network` tests."""
    from florasort.secrets import KNOWN
    monkeypatch.setenv("PBI_HOME", str(tmp_path))
    # Local test servers (range_server, live_server) must never go through a system proxy: with
    # ProxyOverride "<local>" only, Python's registry check does not bypass 127.0.0.1.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    if request.node.get_closest_marker("network") is None:
        for k in {*KEY_VARS, *(n.upper() for n in KNOWN)}:
            monkeypatch.delenv(k, raising=False)
    return tmp_path


@pytest.fixture
def app_ctx(pbi_home):
    """Headless AppContext on tmp_path (missing components become placeholders)."""
    from florasort.app import build_context, shutdown
    ctx = build_context(home=str(pbi_home), mode="headless")
    yield ctx
    shutdown(ctx)


class LiveServer:
    """Raw HTTP client for a running server; paths are sent exactly as given (no normalization)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.port = ctx.port
        self.token = ctx.token
        self.base = f"http://127.0.0.1:{ctx.port}"

    def request(self, method: str, path: str, body=None, headers: dict | None = None, *,
                token: bool = True, cookie: bool = False):
        """(status, headers dict with lower-case names, body bytes). token=True sends X-PBI-Token;
        cookie=True sends the session cookie instead."""
        h = {}
        if token:
            h["X-PBI-Token"] = self.token
        if cookie:
            h["Cookie"] = f"pbi_s={self.token}"
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, body=body, headers=h)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
        finally:
            conn.close()

    def json(self, method: str, path: str, body=None, headers: dict | None = None, **kw):
        status, hdrs, data = self.request(method, path, body, headers, **kw)
        return status, (json.loads(data) if data else None)


@pytest.fixture
def live_server(app_ctx):
    from florasort.app import start_server
    start_server(app_ctx)
    return LiveServer(app_ctx)
