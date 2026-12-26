"""Local HTTP file server with Range support and failure modes, for downloader / installer tests.

    srv = RangeServer({"model/a.bin": b"...", ...}).start()
    srv.url("ok", "model/a.bin")   -> http://127.0.0.1:<port>/ok/model/a.bin

The first path segment is the mode:
    ok        Range honoured (206), Content-Length set
    norange   Range ignored (always 200 with the whole file)
    cut       like ok, but the connection drops after `cut_bytes` bytes of each response
    slow      like ok, but sends `slow_piece` bytes every `slow_delay` seconds
    missing   404
    flaky     500 for the first `flaky_failures` requests, then like ok
Every request is logged as (mode, path, Range header) in srv.log.
"""
from __future__ import annotations

import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep pytest output clean
        pass

    def _serve(self, head: bool) -> None:
        srv: RangeServer = self.server.owner
        mode, _, name = self.path.lstrip("/").partition("/")
        rng = self.headers.get("Range")
        with srv.lock:
            srv.log.append((mode, name, rng))
            srv.counts[mode] = srv.counts.get(mode, 0) + 1
            count = srv.counts[mode]
        data = srv.files.get(name)
        if data is None or mode == "missing":
            self._empty(404)
            return
        if mode == "flaky" and count <= srv.flaky_failures:
            self._empty(500)
            return
        start = 0
        m = re.match(r"bytes=(\d+)-$", rng or "")
        if m and mode != "norange":
            start = int(m.group(1))
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if head:
            return
        try:
            if mode == "cut":
                self.wfile.write(body[:srv.cut_bytes])
                self.wfile.flush()
                self.close_connection = True
                return
            if mode == "slow":
                for i in range(0, len(body), srv.slow_piece):
                    self.wfile.write(body[i:i + srv.slow_piece])
                    self.wfile.flush()
                    time.sleep(srv.slow_delay)
                return
            self.wfile.write(body)
        except (ConnectionError, OSError):
            self.close_connection = True

    def _empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        self._serve(head=False)

    def do_HEAD(self):
        self._serve(head=True)


class RangeServer:
    def __init__(self, files: dict[str, bytes]):
        self.files = dict(files)
        self.log: list[tuple[str, str, str | None]] = []
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()
        self.cut_bytes = 100_000
        self.slow_piece = 8192
        self.slow_delay = 0.05
        self.flaky_failures = 1
        self._httpd: ThreadingHTTPServer | None = None

    def start(self) -> "RangeServer":
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.owner = self
        self._httpd.handle_error = lambda request, client_address: None   # clients hang up on purpose
        threading.Thread(target=self._httpd.serve_forever, daemon=True, name="range-server").start()
        return self

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    def base(self, mode: str = "ok") -> str:
        return f"http://127.0.0.1:{self.port}/{mode}"

    def url(self, mode: str, name: str) -> str:
        return f"{self.base(mode)}/{name}"

    def requests(self, mode: str | None = None) -> list[tuple[str, str, str | None]]:
        with self.lock:
            return [r for r in self.log if mode is None or r[0] == mode]

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
