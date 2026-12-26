"""Logging setup: rotating app.log (5 x 2 MB), crash.log via faulthandler, secret redaction.

Every handler installed here carries RedactFilter, which replaces known key values and
key-looking query/header fragments with "***" — in the message, its args and tracebacks.
"""
from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import re
import sys
import threading
from typing import TYPE_CHECKING, Callable, Iterable

if TYPE_CHECKING:
    from .paths import Paths
    from .secrets import SecretStore

MASK = "***"
_PATTERNS = (
    re.compile(r"(?i)(api[-_]key=)[^&\s\"']+"),
    re.compile(r"(?i)((?:access_token|client_secret)['\"]?\s*[:=]\s*['\"]?)[^&\s'\",}]+"),     # Baidu
    re.compile(r"(?i)(BotAI-API-Key['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"),
    re.compile(r"(?i)(X-PBI-Token['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"),
    re.compile(r"(/auth\?(?:[^\s\"']*&)?t=)[^&\s\"']+"),
)
_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s"

_secret_source: Callable[[], Iterable[str]] | None = None
_extra_values: set[str] = set()
_installed: list[logging.Handler] = []
_crash_file = None
_lock = threading.Lock()


def set_secret_source(fn: Callable[[], Iterable[str]] | None) -> None:
    """Register the callable that lists current secret values (SecretStore.values)."""
    global _secret_source
    _secret_source = fn


def add_secret(value: str) -> None:
    """Also redact this exact value (e.g. the per-run server token)."""
    if value and len(value) >= 4:
        _extra_values.add(value)


def _values() -> list[str]:
    vals = set(_extra_values)
    if _secret_source is not None:
        try:
            vals.update(v for v in _secret_source() if v and len(v) >= 4)
        except Exception:
            pass
    return sorted(vals, key=len, reverse=True)


def redact(text: str) -> str:
    """Mask known key values, `api-key=...`, `BotAI-API-Key: ...` (and our own session token)."""
    if not text:
        return text
    text = str(text)
    for v in _values():
        if v in text:
            text = text.replace(v, MASK)
    for pat in _PATTERNS:
        text = pat.sub(lambda m: m.group(1) + MASK, text)
    return text


class RedactFilter(logging.Filter):
    """Rewrites the record in place so every handler downstream sees the masked text."""

    _fmt = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        red = redact(msg)
        if red != msg or record.args:
            record.msg, record.args = red, None
        if record.exc_info and not record.exc_text:
            record.exc_text = self._fmt.formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


class _LogStream:
    """File-like object forwarding print()/tracebacks to the log (windowed exe has no console)."""

    def __init__(self, logger: logging.Logger, level: int):
        self._logger, self._level, self._buf = logger, level, ""
        self.encoding = "utf-8"

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._logger.log(self._level, line.rstrip())
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            self._logger.log(self._level, self._buf.rstrip())
        self._buf = ""

    def isatty(self) -> bool:
        return False


def setup(paths: "Paths", secrets: "SecretStore", debug=False) -> None:
    """Install the rotating app.log handler (plus stderr when a console exists and debug is on),
    route None stdout/stderr into the log and enable faulthandler into crash.log. Idempotent."""
    global _crash_file
    set_secret_source(secrets.values if secrets is not None else None)
    paths.logs.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    with _lock:
        for h in _installed:
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        _installed.clear()

        fmt = logging.Formatter(_FORMAT)
        fh = logging.handlers.RotatingFileHandler(paths.logs / "app.log", maxBytes=2 * 1024 * 1024,
                                                  backupCount=5, encoding="utf-8", delay=True)
        fh.setFormatter(fmt)
        fh.addFilter(RedactFilter())
        handlers: list[logging.Handler] = [fh]
        if debug and sys.stderr is not None and not isinstance(sys.stderr, _LogStream):
            sh = logging.StreamHandler(sys.stderr)
            sh.setFormatter(fmt)
            sh.addFilter(RedactFilter())
            handlers.append(sh)
        for h in handlers:
            root.addHandler(h)
            _installed.append(h)
        root.setLevel(logging.DEBUG if debug else logging.INFO)
        for noisy in ("urllib3", "PIL", "pywebview", "asyncio"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        if sys.stdout is None:
            sys.stdout = _LogStream(logging.getLogger("stdout"), logging.INFO)
        if sys.stderr is None:
            sys.stderr = _LogStream(logging.getLogger("stderr"), logging.WARNING)

        if _crash_file is None:
            try:
                _crash_file = open(paths.logs / "crash.log", "a", encoding="utf-8")
                faulthandler.enable(_crash_file)
            except (OSError, RuntimeError, ValueError):
                _crash_file = None

    def _excepthook(exc_type, exc, tb):
        logging.getLogger("florasort").critical("uncaught exception", exc_info=(exc_type, exc, tb))

    def _thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        logging.getLogger("florasort").critical(
            "uncaught exception in thread %s", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook


def shutdown() -> None:
    """Flush and detach our handlers (used on exit and by tests)."""
    root = logging.getLogger()
    with _lock:
        for h in _installed:
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        _installed.clear()
