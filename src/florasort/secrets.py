"""API keys (SPEC 4.4): secrets.json holds base64(DPAPI blob) per key, CurrentUser scope.

Environment variables (PLANTNET_API_KEY, BAIDU_API_KEY, BAIDU_SECRET_KEY, ...: the name in upper case) take
precedence over the file.
Note: this module shadows the stdlib `secrets` only inside the package; the rest of the
package therefore never imports the stdlib `secrets` (it uses os.urandom instead).
"""
from __future__ import annotations

import base64
import ctypes
import logging
import os
import sys
import threading
from pathlib import Path

from .errors import BadInput, PbiError
from .fsutil import read_json, write_json
from .llm_vendors import KEY_NAMES

log = logging.getLogger(__name__)

KNOWN = ("plantnet_api_key", "baidu_api_key", "baidu_secret_key", "botai_api_key", *KEY_NAMES)
ENTROPY = b"PlantBatchID-v1"        # never change it: keys that are stored could not be read any more
CRYPTPROTECT_UI_FORBIDDEN = 0x01


# -- DPAPI via ctypes ----------------------------------------------------------------------------
if sys.platform == "win32":
    from ctypes import wintypes

    class _DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    _crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _P = ctypes.POINTER(_DataBlob)
    _crypt32.CryptProtectData.argtypes = [_P, wintypes.LPCWSTR, _P, ctypes.c_void_p, ctypes.c_void_p,
                                          wintypes.DWORD, _P]
    _crypt32.CryptProtectData.restype = wintypes.BOOL
    _crypt32.CryptUnprotectData.argtypes = [_P, ctypes.POINTER(wintypes.LPWSTR), _P, ctypes.c_void_p,
                                            ctypes.c_void_p, wintypes.DWORD, _P]
    _crypt32.CryptUnprotectData.restype = wintypes.BOOL
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p

    def _blob(data: bytes) -> tuple[_DataBlob, ctypes.Array]:
        buf = ctypes.create_string_buffer(data, len(data))
        return _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    def _take(out: _DataBlob) -> bytes:
        try:
            return ctypes.string_at(out.pbData, out.cbData)
        finally:
            _kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))

    def dpapi_protect(data: bytes, entropy: bytes = ENTROPY) -> bytes:
        blob_in, _keep1 = _blob(data)
        blob_ent, _keep2 = _blob(entropy)
        out = _DataBlob()
        if not _crypt32.CryptProtectData(ctypes.byref(blob_in), "FloraSort", ctypes.byref(blob_ent),
                                         None, None, CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out)):
            raise PbiError("无法加密保存密钥（DPAPI）", detail=f"WinError {ctypes.get_last_error()}")
        return _take(out)

    def dpapi_unprotect(blob: bytes, entropy: bytes = ENTROPY) -> bytes:
        blob_in, _keep1 = _blob(blob)
        blob_ent, _keep2 = _blob(entropy)
        out = _DataBlob()
        if not _crypt32.CryptUnprotectData(ctypes.byref(blob_in), None, ctypes.byref(blob_ent),
                                           None, None, CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out)):
            raise PbiError("无法解密已保存的密钥（可能来自其他用户或电脑）",
                           detail=f"WinError {ctypes.get_last_error()}")
        return _take(out)
else:  # pragma: no cover - the app targets Windows; keep the module importable elsewhere
    def dpapi_protect(data: bytes, entropy: bytes = ENTROPY) -> bytes:
        raise PbiError("当前系统不支持 DPAPI，只能用环境变量提供密钥")

    def dpapi_unprotect(blob: bytes, entropy: bytes = ENTROPY) -> bytes:
        raise PbiError("当前系统不支持 DPAPI，只能用环境变量提供密钥")


def env_name(name: str) -> str:
    return name.upper()


class SecretStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._plain: dict[str, str] = {}
        self._loaded_mtime: float | None = -1.0

    # -- public API ----------------------------------------------------------------------------
    def get(self, name) -> str:
        """The key's value, "" when not set (env var first, then the DPAPI file)."""
        self._check(name)
        env = os.environ.get(env_name(name), "").strip()
        if env:
            return env
        with self._lock:
            self._refresh()
            return self._plain.get(name, "")

    def set(self, name, value: str) -> None:
        self._check(name)
        value = (value or "").strip()
        if not value:
            self.delete(name)
            return
        if len(value) > 4096 or any(c in value for c in "\r\n\t"):
            raise BadInput("密钥格式不对")
        with self._lock:
            self._refresh()
            raw = read_json(self.path, {}) or {}
            raw[name] = base64.b64encode(dpapi_protect(value.encode("utf-8"))).decode("ascii")
            self._save(raw)
            self._plain[name] = value

    def delete(self, name) -> None:
        self._check(name)
        with self._lock:
            self._refresh()
            raw = read_json(self.path, {}) or {}
            if name in raw:
                del raw[name]
                self._save(raw)
            self._plain.pop(name, None)

    def status(self) -> dict:
        out = {}
        for name in KNOWN:
            env = os.environ.get(env_name(name), "").strip()
            if env:
                value, source = env, "env"
            else:
                with self._lock:
                    self._refresh()
                    value = self._plain.get(name, "")
                source = "dpapi" if value else ""
            out[name] = {"set": bool(value), "last4": value[-4:] if len(value) >= 8 else "", "source": source}
        return out

    def values(self) -> list[str]:
        """Every known secret value (env and file), for log redaction."""
        vals = [os.environ.get(env_name(n), "").strip() for n in KNOWN]
        with self._lock:
            try:
                self._refresh()
            except Exception:  # redaction must never fail
                pass
            vals += list(self._plain.values())
        return [v for v in dict.fromkeys(vals) if v]

    # -- internals -----------------------------------------------------------------------------
    @staticmethod
    def _check(name) -> None:
        if name not in KNOWN:
            raise BadInput(f"未知的密钥名称：{name}")

    def _save(self, raw: dict) -> None:
        write_json(self.path, raw)
        self._loaded_mtime = self._mtime()

    def _mtime(self) -> float | None:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return None

    def _refresh(self) -> None:
        mtime = self._mtime()
        if mtime == self._loaded_mtime:
            return
        self._loaded_mtime = mtime
        self._plain = {}
        raw = read_json(self.path, {}) if mtime is not None else {}
        if not isinstance(raw, dict):
            return
        for name in KNOWN:
            enc = raw.get(name)
            if not enc:
                continue
            try:
                self._plain[name] = dpapi_unprotect(base64.b64decode(enc)).decode("utf-8")
            except Exception as exc:
                log.warning("cannot decrypt %s from %s: %s", name, self.path.name, exc)
