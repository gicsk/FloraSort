"""Small filesystem / text helpers (frozen contract, SPEC section 3.2)."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_SLUG_BAD = re.compile(r"[^\w\-.()一-鿿]")


def read_json(path, default=None) -> Any:
    """Load a JSON file; a missing or unreadable file gives `default` (a warning is logged
    when the file exists but cannot be parsed)."""
    p = Path(path)
    try:
        with open(p, encoding="utf-8-sig") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as exc:
        log.warning("cannot read %s: %s", p, exc)
        return default


def write_json(path, obj, indent=1) -> None:
    """Atomic write: dump to a temp file next to `path`, fsync, then os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=indent)
            fh.flush()
            os.fsync(fh.fileno())
        _replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _replace(src: Path, dst: Path) -> None:
    # On Windows the target may be briefly held open by a reader, an indexer or antivirus.
    for delay in (0.05, 0.1, 0.25, 0.5, 1.0):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(src, dst)


def now_iso() -> str:
    """Local time to the second, e.g. "2026-11-18T10:20:00"."""
    return datetime.now().replace(microsecond=0).isoformat()


def slug(text: str, maxlen=40) -> str:
    """Keep letters, digits, CJK and -_.(); everything else becomes "_"."""
    s = _SLUG_BAD.sub("_", str(text).strip())[:maxlen]
    if s.startswith("."):  # never produce "." / ".." or hidden names
        s = "_" + s[1:]
    return s or "_"


def short_id(prefix_text: str) -> str:
    """slug(text)[:32] + "-" + 4 random hex digits."""
    return f"{slug(prefix_text)[:32]}-{os.urandom(2).hex()}"
