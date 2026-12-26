"""HTTP sessions honoring config.network (proxy mode, timeout) — SPEC 4.3 / 5.1: fresh ones for
downloads (session_factory), per-thread reused ones for the API clients (SharedSessions)."""
from __future__ import annotations

import threading
import time
import weakref

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import __version__

USER_AGENT = "FloraSort/" + ".".join(__version__.split(".")[:2])
CONNECT_TIMEOUT = 15.0


WITHIN = "X-PBI-Within"          # not sent: a POST is not repeated later than this many seconds after it began


class TimeoutSession(requests.Session):
    """requests.Session with a default (connect, read) timeout applied to every request."""

    def __init__(self, timeout: float | tuple[float, float]):
        super().__init__()
        self.default_timeout = timeout

    def request(self, method, url, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self.default_timeout
        return super().request(method, url, **kwargs)


class _Body:
    """The body of a POST. It notes when the connection takes it: from then on the server may have it."""

    def __init__(self, data):
        self.data = data.encode("utf-8") if isinstance(data, str) else data
        self.taken = False

    def __iter__(self):
        self.taken = True
        yield self.data


class _Adapter(HTTPAdapter):
    """urllib3 repeats GET and HEAD. A POST is only repeated while its body was not taken: urllib3 alone would
    send it again when the answer is lost behind a proxy or in a TLS error, whatever allowed_methods says, and
    use up several calls of a quota. Exceptions of a POST get `pbi_sent`: may the server have had it?"""

    def __init__(self, **kw):
        super().__init__(**kw)
        self._once = HTTPAdapter(**{**kw, "max_retries": 0})

    def send(self, request, **kw):
        if request.method != "POST":
            return super().send(request, **kw)
        data = request.body
        end = time.monotonic() + float(request.headers.pop(WITHIN, "inf"))
        for wait in (0, 1, 2, None):
            body = _Body(data) if isinstance(data, (bytes, str)) else None
            request.body = body or data
            try:
                return self._once.send(request, **kw)
            except requests.RequestException as exc:
                exc.pbi_sent = body is None or body.taken
                if exc.pbi_sent or wait is None or time.monotonic() > end or not isinstance(exc, requests.ConnectionError):
                    raise
            finally:
                request.body = data
            time.sleep(wait)

    def close(self):
        super().close()
        self._once.close()


def _get(config, key, default):
    try:
        value = config.get(key, default)
    except Exception:
        return default
    return default if value is None else value


def session(config) -> requests.Session:
    """New Session: UA "FloraSort/1.0"; proxy mode system / none / custom; GET and HEAD
    retried 3 times on connection errors and 5xx, POST only when the connection failed (_Adapter), so no
    quota is spent twice."""
    read_timeout = float(_get(config, "network.timeout_s", 60))
    s = TimeoutSession((min(CONNECT_TIMEOUT, read_timeout), read_timeout))
    s.headers["User-Agent"] = USER_AGENT

    mode = _get(config, "network.proxy", "system")
    if mode == "none":
        s.trust_env = False
        s.proxies = {}
    elif mode == "custom":
        url = str(_get(config, "network.proxy_url", "")).strip()
        # trust_env would let environment proxies override the session's (requests quirk).
        s.trust_env = False
        if url:
            s.proxies = {"http": url, "https": url}
    # "system": requests' default (environment variables and the Windows registry settings).

    retry = Retry(total=3, connect=3, read=3, status=3, backoff_factor=0.5,
                  status_forcelist=(500, 502, 503, 504), allowed_methods=frozenset({"GET", "HEAD"}),
                  raise_on_status=False, respect_retry_after_header=True)
    adapter = _Adapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def session_factory(config):
    """Zero-argument callable returning a fresh session (downloads: one session per download)."""
    return lambda: session(config)


def _settings_key(config) -> tuple:
    return (str(_get(config, "network.proxy", "system")), str(_get(config, "network.proxy_url", "")).strip(),
            float(_get(config, "network.timeout_s", 60)))


class SharedSessions:
    """Zero-argument callable like session_factory(config), for the API clients (Pl@ntNet, BotAI,
    GBIF, iNaturalist): each thread gets its own session back until the network settings change,
    so connections - and their TLS handshakes, 0.5-1 s each to Europe through a proxy - are reused,
    and a new proxy or timeout applies from the next request on. Callers must not close these
    (use release()); close_all() at shutdown."""

    def __init__(self, config):
        self.config = config
        self._local = threading.local()
        self._all: "weakref.WeakSet[requests.Session]" = weakref.WeakSet()
        self._lock = threading.Lock()

    def __call__(self) -> requests.Session:
        key = _settings_key(self.config)
        cur = getattr(self._local, "entry", None)
        if cur is not None and cur[0] == key:
            return cur[1]
        s = session(self.config)
        s.pbi_shared = True
        self._local.entry = (key, s)
        with self._lock:
            self._all.add(s)
        if cur is not None:              # settings changed: this thread's old session is done
            _close(cur[1])
        return s

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._all)
        for s in sessions:
            _close(s)


def is_shared(s) -> bool:
    return bool(getattr(s, "pbi_shared", False))


def release(s) -> None:
    """End of a call: close a session from session_factory(), keep one from SharedSessions."""
    if s is not None and not is_shared(s):
        _close(s)


def _close(s) -> None:
    try:
        s.close()
    except Exception:
        pass
