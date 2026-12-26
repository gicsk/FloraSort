"""Single instance: a named mutex, and a way to bring the running instance to the front."""
from __future__ import annotations

import json
import logging
import sys
import urllib.request
from typing import TYPE_CHECKING

from ..fsutil import read_json

if TYPE_CHECKING:
    from ..paths import Paths

log = logging.getLogger(__name__)

MUTEX_NAME = "Local\\PlantBatchID"      # the old name: the test versions use the same data and must not run beside this one
ERROR_ALREADY_EXISTS = 183
_handle = None  # keep the mutex handle alive for the life of the process


def acquire() -> bool:
    """Create the named mutex; False when another instance already holds it."""
    global _handle
    if _handle is not None:
        return True
    if sys.platform != "win32":
        return True
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.CreateMutexW(None, False, MUTEX_NAME)
    err = ctypes.get_last_error()
    if not handle:
        log.warning("CreateMutexW failed (WinError %s); assuming single instance", err)
        return True
    if err == ERROR_ALREADY_EXISTS:
        k32.CloseHandle(handle)
        return False
    _handle = handle
    return True


def notify_existing(paths: "Paths") -> bool:
    """Read run/server.json and POST /api/system/focus to the running instance."""
    info = read_json(paths.server_json, None)
    if not isinstance(info, dict) or not info.get("port") or not info.get("token"):
        return False
    url = f"http://127.0.0.1:{int(info['port'])}/api/system/focus"
    req = urllib.request.Request(url, data=b"{}", method="POST", headers={
        "X-PBI-Token": str(info["token"]), "X-PBI": "1", "Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy
    try:
        with opener.open(req, timeout=3) as resp:
            json.loads(resp.read() or b"{}")
            return resp.status == 200
    except Exception as exc:
        log.info("could not reach the running instance: %s", exc)
        return False
