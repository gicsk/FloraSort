"""Threading wsgiref server bound to 127.0.0.1 (SPEC 5.1)."""
from __future__ import annotations

import logging
import socket
import socketserver
import threading
from typing import Any
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer

log = logging.getLogger(__name__)

# Unread request bodies up to this size are drained before the connection closes. Windows answers
# a close with unread data by RST, and the client then loses the response (e.g. a 403 or a POST
# whose handler ignores the body).
DRAIN_LIMIT = 8 * 1024 * 1024


class _Handler(WSGIRequestHandler):
    def log_message(self, format, *args):  # route access logs to logging (debug level)
        log.debug("%s - %s", self.address_string(), format % args)

    def address_string(self):  # no reverse DNS
        return self.client_address[0]


class _LimitedInput:
    """wsgi.input wrapper that never reads past Content-Length and can drain the rest."""

    def __init__(self, stream, length: int):
        self._stream = stream
        self.remaining = length

    def read(self, size: int = -1) -> bytes:
        if self.remaining <= 0:
            return b""
        size = self.remaining if size is None or size < 0 else min(size, self.remaining)
        data = self._stream.read(size)
        self.remaining -= len(data)
        if not data:
            self.remaining = 0
        return data

    def readline(self, size: int = -1) -> bytes:
        if self.remaining <= 0:
            return b""
        size = self.remaining if size is None or size < 0 else min(size, self.remaining)
        data = self._stream.readline(size)
        self.remaining -= len(data)
        if not data:
            self.remaining = 0
        return data

    def readlines(self, hint: int = -1) -> list[bytes]:
        lines = []
        while True:
            line = self.readline()
            if not line:
                return lines
            lines.append(line)

    def __iter__(self):
        return iter(self.readline, b"")

    def drain(self, limit: int) -> None:
        if self.remaining <= 0 or self.remaining > limit:
            return
        try:
            while self.read(65536):
                pass
        except OSError:
            pass


class _DrainInput:
    """WSGI middleware: bound wsgi.input to Content-Length, drain leftovers after the app ran."""

    def __init__(self, app):
        self.app = app

    def __call__(self, environ, start_response):
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = 0
        body = None
        if length > 0:
            body = environ["wsgi.input"] = _LimitedInput(environ["wsgi.input"], length)
        result = self.app(environ, start_response)
        if body is not None:
            body.drain(DRAIN_LIMIT)
        return result


class ThreadingWSGIServer(socketserver.ThreadingMixIn, WSGIServer):
    daemon_threads = True
    allow_reuse_address = False   # on Windows SO_REUSEADDR would let a second socket share the port

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)   # skip HTTPServer's getfqdn() lookup
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port
        self.setup_environ()

    def set_app(self, application):
        super().set_app(_DrainInput(application) if application is not None else None)

    def handle_error(self, request, client_address):
        log.debug("connection error from %s", client_address, exc_info=True)


def _not_ready(environ, start_response):
    start_response("503 Service Unavailable", [("Content-Type", "text/plain; charset=utf-8")])
    return ["正在启动…".encode("utf-8")]


def serve(app, host="127.0.0.1", port=0) -> tuple[Any, int]:
    """Start serving `app` in a daemon thread; returns (server, port). `app` may be None and set
    later with server.set_app(app) — requests before that get 503."""
    if host != "127.0.0.1":
        raise ValueError("FloraSort only binds 127.0.0.1")
    server = ThreadingWSGIServer((host, int(port)), _Handler)
    server.set_app(app or _not_ready)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25},
                         name="pbi-http", daemon=True)
    t.start()
    server.thread = t
    return server, server.server_port
